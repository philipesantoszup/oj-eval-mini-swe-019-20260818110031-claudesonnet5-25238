#pragma once
#include "simulator.hpp"
#include <string>
#include <vector>
namespace sjtu {

// Compute A (m x n) @ B (n x q) via rank-1 decomposition along the
// contraction dimension n, to avoid the expensive O(n^2) factor in the
// simulator's MatMul cost model (5*m*n^2*q). Splitting into n rank-1
// updates costs 5*m*q per update (n of them) = 5*m*n*q total for the
// matmuls, which is much cheaper for large n.
// getA(j) should return column j of A (m x 1), getB(j) should return
// row j of B (1 x q). Both A and B must be in SRAM, contraction dim is n.
// The result is left in SRAM and returned as *result (allocated with
// allocator, name prefix given).
Matrix *RankOneMatMul(Matrix *A, Matrix *B, size_t n, GpuSimulator &gpu_sim,
                      MatrixMemoryAllocator &allocator,
                      const std::string &prefix) {
  Matrix *accum = nullptr;
  for (size_t j = 0; j < n; ++j) {
    Matrix *aj = allocator.Allocate(prefix + "_aj_" + std::to_string(j));
    gpu_sim.GetColumn(A, j, aj, kInSharedMemory);
    Matrix *bj = allocator.Allocate(prefix + "_bj_" + std::to_string(j));
    gpu_sim.GetRow(B, j, bj, kInSharedMemory);
    // bj is (1 x q) already if B is n x q (row j). aj is (m x 1) (column j).
    Matrix *prod = allocator.Allocate(prefix + "_prod_" + std::to_string(j));
    gpu_sim.MatMul(aj, bj, prod);
    gpu_sim.ReleaseMatrix(aj);
    gpu_sim.ReleaseMatrix(bj);
    if (accum == nullptr) {
      accum = prod;
    } else {
      Matrix *new_accum =
          allocator.Allocate(prefix + "_accum_" + std::to_string(j));
      gpu_sim.MatAdd(accum, prod, new_accum);
      gpu_sim.ReleaseMatrix(accum);
      gpu_sim.ReleaseMatrix(prod);
      accum = new_accum;
    }
  }
  return accum;
}

// Compute A (m x n) @ B^T where B is (m2 x n) i.e. we want A @ B^T with
// contraction along n (columns of both A and B). This uses columns of
// A and columns of B (both length n) as the rank-1 update source vectors:
// (A @ B^T)[p, r] = sum_j A[p,j] * B[r,j]. So for each j, outer(A[:,j],
// B[:,j]) added up. We need B[:,j] as a row vector (1 x m2), so we
// transpose the extracted column.
Matrix *RankOneMatMulTransposed(Matrix *A, Matrix *B, size_t n,
                                GpuSimulator &gpu_sim,
                                MatrixMemoryAllocator &allocator,
                                const std::string &prefix) {
  Matrix *accum = nullptr;
  for (size_t j = 0; j < n; ++j) {
    Matrix *aj = allocator.Allocate(prefix + "_aj_" + std::to_string(j));
    gpu_sim.GetColumn(A, j, aj, kInSharedMemory);
    Matrix *bj = allocator.Allocate(prefix + "_bj_" + std::to_string(j));
    gpu_sim.GetColumn(B, j, bj, kInSharedMemory);
    gpu_sim.Transpose(bj, kInSharedMemory); // bj becomes (1 x m2)
    Matrix *prod = allocator.Allocate(prefix + "_prod_" + std::to_string(j));
    gpu_sim.MatMul(aj, bj, prod);
    gpu_sim.ReleaseMatrix(aj);
    gpu_sim.ReleaseMatrix(bj);
    if (accum == nullptr) {
      accum = prod;
    } else {
      Matrix *new_accum =
          allocator.Allocate(prefix + "_accum_" + std::to_string(j));
      gpu_sim.MatAdd(accum, prod, new_accum);
      gpu_sim.ReleaseMatrix(accum);
      gpu_sim.ReleaseMatrix(prod);
      accum = new_accum;
    }
  }
  return accum;
}

void Calculate(std::vector<Matrix *> keys, std::vector<Matrix *> values,
               Rater &rater, GpuSimulator &gpu_sim,
               MatrixMemoryAllocator matrix_memory_allocator) {
  assert(keys.size() == values.size());
  Matrix *k_cat = nullptr; // Persistent running concat of keys, in SRAM.
  Matrix *v_cat = nullptr; // Persistent running concat of values, in SRAM.
  for (size_t i = 0; i < keys.size(); ++i) {
    auto current_query = rater.GetNextQuery();

    // Move new key/value into SRAM.
    gpu_sim.MoveMatrixToSharedMem(keys[i]);
    gpu_sim.MoveMatrixToSharedMem(values[i]);

    if (i == 0) {
      k_cat = keys[i];
      v_cat = values[i];
    } else {
      Matrix *new_k_cat = matrix_memory_allocator.Allocate(
          "k_cat_" + std::to_string(i));
      gpu_sim.Concat(k_cat, keys[i], new_k_cat, 0, kInSharedMemory);
      Matrix *new_v_cat = matrix_memory_allocator.Allocate(
          "v_cat_" + std::to_string(i));
      gpu_sim.Concat(v_cat, values[i], new_v_cat, 0, kInSharedMemory);
      gpu_sim.ReleaseMatrix(k_cat);
      gpu_sim.ReleaseMatrix(keys[i]);
      gpu_sim.ReleaseMatrix(v_cat);
      gpu_sim.ReleaseMatrix(values[i]);
      k_cat = new_k_cat;
      v_cat = new_v_cat;
    }

    size_t m = i + 1; // number of rows in query / accumulated keys so far.
    size_t d = keys[i]->GetColumnNum(); // feature dimension (known statically).

    // Move query to SRAM.
    gpu_sim.MoveMatrixToSharedMem(current_query);

    // QK^T via rank-1 decomposition along feature dimension d.
    Matrix *qk = RankOneMatMulTransposed(
        current_query, k_cat, d, gpu_sim, matrix_memory_allocator,
        "qk_" + std::to_string(i));
    gpu_sim.ReleaseMatrix(current_query);

    // exp(QK^T) elementwise.
    Matrix *exp_qk =
        matrix_memory_allocator.Allocate("exp_qk_" + std::to_string(i));
    gpu_sim.MatExp(qk, exp_qk);
    gpu_sim.ReleaseMatrix(qk);

    // Row-wise normalize to build the softmax matrix.
    Matrix *softmax_full = nullptr;
    for (size_t r = 0; r < m; ++r) {
      Matrix *row = matrix_memory_allocator.Allocate(
          "row_" + std::to_string(i) + "_" + std::to_string(r));
      gpu_sim.GetRow(exp_qk, r, row, kInSharedMemory);
      Matrix *row_sum = matrix_memory_allocator.Allocate(
          "row_sum_" + std::to_string(i) + "_" + std::to_string(r));
      gpu_sim.Sum(row, row_sum);
      Matrix *norm_row = matrix_memory_allocator.Allocate(
          "norm_row_" + std::to_string(i) + "_" + std::to_string(r));
      gpu_sim.MatDiv(row, row_sum, norm_row);
      gpu_sim.ReleaseMatrix(row);
      gpu_sim.ReleaseMatrix(row_sum);
      if (r == 0) {
        softmax_full = norm_row;
      } else {
        Matrix *new_softmax = matrix_memory_allocator.Allocate(
            "softmax_" + std::to_string(i) + "_" + std::to_string(r));
        gpu_sim.Concat(softmax_full, norm_row, new_softmax, 0,
                       kInSharedMemory);
        gpu_sim.ReleaseMatrix(softmax_full);
        gpu_sim.ReleaseMatrix(norm_row);
        softmax_full = new_softmax;
      }
    }
    gpu_sim.ReleaseMatrix(exp_qk);

    // Softmax(QK^T) @ V via rank-1 decomposition along key-index dim m.
    Matrix *answer_sram = RankOneMatMul(
        softmax_full, v_cat, m, gpu_sim, matrix_memory_allocator,
        "sv_" + std::to_string(i));
    gpu_sim.ReleaseMatrix(softmax_full);

    // Move answer to HBM.
    gpu_sim.MoveMatrixToGpuHbm(answer_sram);

    gpu_sim.Run(false, &matrix_memory_allocator);
    rater.CommitAnswer(*answer_sram);
  }
}

void Test(Rater &rater, GpuSimulator &gpu_sim,
          MatrixMemoryAllocator &matrix_memory_allocator) {
  Calculate(rater.keys_, rater.values_, rater, gpu_sim,
            matrix_memory_allocator);
  rater.PrintResult(gpu_sim);
}

} // namespace sjtu
