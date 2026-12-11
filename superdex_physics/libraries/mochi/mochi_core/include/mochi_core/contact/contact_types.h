/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <mochi_core/utils/dynamic_array.h>
#include <mochi_core/utils/nd_array.h>
#include <mochi_core/utils/simd.h>
#include <mochi_core/utils/vmatrix.h>

#include <array>

namespace mochi {
/**
 * @brief SDF and gradient for each sample point that contacted the collider
 */
struct SdfInfo {
  // PERFORMANCE: All arrays should contain POD types for fast resize and clear.

  /**
   * @brief Value of the signed distance.
   * @note Negative values are inside the collider.
   */
  DynamicArray<real> val = {};

  /**
   * @brief Gradient of the signed distance for each sample point in contact, expressed in the
   * collider's local frame.
   * @note 1-to-1 with val
   * @note Same as the collider's normal for exact SDFs, but it may not be unitary for inexact SDFs.
   * The collider's normal can always be recovered by normalizing the gradient of the SDF.
   */
  DynamicArray<Real3> grad = {};

  /** @brief Construct with default allocator */
  SdfInfo() = default;

  /** @brief Construct with custom allocator */
  explicit SdfInfo(Allocator* allocator) : val(allocator), grad(allocator) {}

  /** @brief Return true if there is no data */
  bool empty() const {
    CheckSizes();
    return val.empty();
  }

  /** @brief Return the size of the arrays */
  size_t size() const {
    CheckSizes();
    return val.size();
  }

  void reserve(size_t capacity) {
    val.reserve(capacity);
    grad.reserve(capacity);
  }

  /** @brief Resize the arrays with default values */
  void resize(size_t size) {
    val.resize(size);
    grad.resize(size);
  }

  /** @brief Resize the arrays without initializing new elements */
  void resize_noinit(size_t size) {
    val.resize_noinit(size);
    grad.resize_noinit(size);
  }

  /** @brief Clear the contact info without releasing memory */
  void clear() {
    CheckSizes();
    val.clear();
    grad.clear();
  }

  /** @brief Push a new contact */
  MOCHI_FORCE_INLINE void push_back(real v, Real3 const& g) {
    val.push_back(v);
    grad.push_back(g);
  }

  /** @brief Append all the contact info from another SdfInfo to this one */
  void append(SdfInfo const& rhs) {
    val.append(rhs.val);
    grad.append(rhs.grad);
    CheckSizes();
  }

 private:
  void CheckSizes() const {
    MOCHI_ASSERT_VERBOSE(grad.size() == val.size(), "Mismatched gradient and value sizes.");
  }
};

/*
  For deformable colliders, Jacobian of deformed position wrt dofs.
*/
struct ColliderJacDofs {
  // To avoid dynamic memory allocation, we set a maximum number of dofs.
  static constexpr int kMaxDoFs = 60;
  NdArray<Vec4r, kMaxDoFs> jac = {};
  std::array<int, kMaxDoFs> inds =
      {}; // Indices of the dofs (local to the actor, not global to the sim)
};

/**
 * @brief Variable-width counterpart of an array of @ref ColliderJacDofs, for deformable colliders
 * whose contacts depend on more DoFs than ColliderJacDofs holds (e.g. RIMLS surfaces, where a
 * contact depends on every vertex in the support of the query point). Each row is one contact.
 */
struct WideColliderJacDofs {
  // PERFORMANCE: All arrays should contain POD types for fast resize and clear.

  /// Row offsets into inds and jac, of size NumRows() + 1, or empty when there are no rows.
  DynamicArray<int> offsets = {};
  /// DoF indices (local to the actor), increasing within a row.
  DynamicArray<int> inds = {};
  /// Jacobian of the world position of the collider's material point wrt each DoF in inds.
  DynamicArray<Vec4r> jac = {};

  [[nodiscard]] bool empty() const {
    return offsets.size() <= 1;
  }

  [[nodiscard]] int NumRows() const {
    return offsets.empty() ? 0 : static_cast<int>(offsets.size()) - 1;
  }

  [[nodiscard]] int RowSize(int row) const {
    return offsets[row + 1] - offsets[row];
  }

  [[nodiscard]] int MaxRowSize() const {
    int maxSize = 0;
    for (int row = 0; row < NumRows(); ++row) {
      maxSize = RowSize(row) > maxSize ? RowSize(row) : maxSize;
    }
    return maxSize;
  }

  [[nodiscard]] Span<int const> RowInds(int row) const {
    return {inds.data() + offsets[row], static_cast<size_t>(RowSize(row))};
  }

  [[nodiscard]] Span<Vec4r const> RowJac(int row) const {
    return {jac.data() + offsets[row], static_cast<size_t>(RowSize(row))};
  }

  /// @brief Appends a row. rowInds and rowJac are 1-to-1.
  void AppendRow(Span<int const> rowInds, Span<Vec4r const> rowJac) {
    MOCHI_ASSERT_VERBOSE(rowInds.size() == rowJac.size());
    if (offsets.empty()) {
      offsets.push_back(0);
    }
    for (size_t i = 0; i < rowInds.size(); ++i) {
      inds.push_back(rowInds[i]);
      jac.push_back(rowJac[i]);
    }
    offsets.push_back(static_cast<int>(inds.size()));
  }

  void clear() {
    offsets.clear();
    inds.clear();
    jac.clear();
  }
};

/*
  Parameters for contact detection
*/
struct ContactDetectionParams {
  // Tolerance value to use during contact detection
  real tolerance = 1e-3_r;
  // If true, acceleration structures will be used for detection.
  bool useAccelerationStructures = true;
};

} // namespace mochi
