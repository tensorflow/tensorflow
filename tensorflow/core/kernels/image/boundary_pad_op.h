/* Copyright 2026 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef TENSORFLOW_CORE_KERNELS_IMAGE_BOUNDARY_PAD_OP_H_
#define TENSORFLOW_CORE_KERNELS_IMAGE_BOUNDARY_PAD_OP_H_

#include <type_traits>

#include "unsupported/Eigen/CXX11/Tensor"  // from @eigen_archive
#include "tensorflow/core/framework/tensor_types.h"
#include "tensorflow/core/platform/types.h"

namespace tensorflow {

// How values outside the input are produced by the BoundaryPad op. For an
// input [1, 2, 3] padded by [2, 2]:
//   kCircular: [2, 3, 1, 2, 3, 1, 2]  (the input wraps around periodically)
//   kEdge:     [1, 1, 1, 2, 3, 3, 3]  (the border value is replicated)
enum class BoundaryPadMode : int { kCircular = 0, kEdge = 1 };

}  // namespace tensorflow

namespace Eigen {
template <typename PaddingDimensions, typename XprType>
class TensorBoundaryPadOp;

namespace internal {
template <typename PaddingDimensions, typename XprType>
struct traits<TensorBoundaryPadOp<PaddingDimensions, XprType>>
    : public traits<XprType> {
  typedef typename XprType::Scalar Scalar;
  typedef traits<XprType> XprTraits;
  typedef typename XprTraits::StorageKind StorageKind;
  typedef typename XprTraits::Index Index;
  typedef typename XprType::Nested Nested;
  typedef std::remove_reference_t<Nested> _Nested;
  static constexpr int NumDimensions = XprTraits::NumDimensions;
  static constexpr int Layout = XprTraits::Layout;
};

template <typename PaddingDimensions, typename XprType>
struct eval<TensorBoundaryPadOp<PaddingDimensions, XprType>, Eigen::Dense> {
  typedef const TensorBoundaryPadOp<PaddingDimensions, XprType>& type;
};

}  // namespace internal

template <typename PaddingDimensions, typename XprType>
class TensorBoundaryPadOp
    : public TensorBase<TensorBoundaryPadOp<PaddingDimensions, XprType>,
                        ReadOnlyAccessors> {
 public:
  typedef typename Eigen::internal::traits<TensorBoundaryPadOp>::Scalar Scalar;
  typedef typename Eigen::NumTraits<Scalar>::Real RealScalar;
  typedef typename XprType::CoeffReturnType CoeffReturnType;
  typedef
      typename Eigen::internal::ref_selector<TensorBoundaryPadOp>::type Nested;
  typedef typename Eigen::internal::traits<TensorBoundaryPadOp>::StorageKind
      StorageKind;
  typedef typename Eigen::internal::traits<TensorBoundaryPadOp>::Index Index;

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE TensorBoundaryPadOp(
      const XprType& expr, const PaddingDimensions& padding_dims,
      ::tensorflow::BoundaryPadMode mode)
      : xpr_(expr), padding_dims_(padding_dims), mode_(mode) {}

  EIGEN_DEVICE_FUNC
  const PaddingDimensions& padding() const { return padding_dims_; }

  EIGEN_DEVICE_FUNC
  ::tensorflow::BoundaryPadMode mode() const { return mode_; }

  EIGEN_DEVICE_FUNC
  const typename internal::remove_all<typename XprType::Nested>::type&
  expression() const {
    return xpr_;
  }

 protected:
  typename XprType::Nested xpr_;
  const PaddingDimensions padding_dims_;
  const ::tensorflow::BoundaryPadMode mode_;
};

// Eval as rvalue
template <typename PaddingDimensions, typename ArgType, typename Device>
struct TensorEvaluator<const TensorBoundaryPadOp<PaddingDimensions, ArgType>,
                       Device> {
  typedef TensorBoundaryPadOp<PaddingDimensions, ArgType> XprType;
  typedef typename XprType::Index Index;
  static constexpr int Dims = internal::array_size<PaddingDimensions>::value;
  typedef DSizes<Index, Dims> Dimensions;
  typedef typename XprType::Scalar Scalar;
  typedef typename XprType::CoeffReturnType CoeffReturnType;
  typedef typename PacketType<CoeffReturnType, Device>::type PacketReturnType;

  enum {
    IsAligned = false,
    PacketAccess = TensorEvaluator<ArgType, Device>::PacketAccess,
    BlockAccess = false,
    BlockAccessV2 = false,
    PreferBlockAccess = false,
    Layout = TensorEvaluator<ArgType, Device>::Layout,
    CoordAccess = true,
    RawAccess = false
  };

  //===- Tensor block evaluation strategy (see TensorBlock.h) -------------===//
  typedef internal::TensorBlockNotImplemented TensorBlock;
  //===--------------------------------------------------------------------===//

  EIGEN_STRONG_INLINE TensorEvaluator(const XprType& op, const Device& device)
      : impl_(op.expression(), device),
        padding_(op.padding()),
        circular_(op.mode() == ::tensorflow::BoundaryPadMode::kCircular) {
    EIGEN_STATIC_ASSERT(Dims > 0, YOU_MADE_A_PROGRAMMING_MISTAKE)

    // This should trigger compilation error if padding dimensions and
    // expression dimensions do not match.
    dimensions_ = impl_.dimensions();
    for (int dim = 0; dim < Dims; ++dim) {
      // Circular mode wraps around at most once; edge mode can pad by any
      // amount, but needs at least one value to replicate.
      if (circular_) {
        eigen_assert(padding_[dim].first <= dimensions_[dim]);
        eigen_assert(padding_[dim].second <= dimensions_[dim]);
      } else {
        eigen_assert(dimensions_[dim] > 0 ||
                     (padding_[dim].first == 0 && padding_[dim].second == 0));
      }
      dimensions_[dim] += padding_[dim].first + padding_[dim].second;
    }

    const auto& input_dims = impl_.dimensions();
    if (static_cast<int>(Layout) == static_cast<int>(ColMajor)) {
      input_strides_[0] = 1;
      output_strides_[0] = 1;
      for (int i = 0; i < Dims - 1; ++i) {
        input_strides_[i + 1] = input_strides_[i] * input_dims[i];
        output_strides_[i + 1] = output_strides_[i] * dimensions_[i];
      }
    } else {
      input_strides_[numext::maxi(0, Dims - 1)] = 1;
      output_strides_[numext::maxi(0, Dims - 1)] = 1;
      for (int i = Dims - 1; i > 0; --i) {
        input_strides_[i - 1] = input_strides_[i] * input_dims[i];
        output_strides_[i - 1] = output_strides_[i] * dimensions_[i];
      }
    }
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE const Dimensions& dimensions() const {
    return dimensions_;
  }

  EIGEN_STRONG_INLINE bool evalSubExprsIfNeeded(Scalar*) {
    impl_.evalSubExprsIfNeeded(nullptr);
    return true;
  }

  EIGEN_STRONG_INLINE void cleanup() { impl_.cleanup(); }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE CoeffReturnType
  coeff(Index index) const {
    eigen_assert(index < dimensions().TotalSize());
    const Index input_index = ToInputIndex(index);
    return impl_.coeff(input_index);
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE CoeffReturnType
  coeff(array<Index, Dims> coords) const {
    for (int dim = 0; dim < Dims; ++dim) {
      coords[dim] = ToInputCoord(coords[dim], dim);
    }
    ReadInputHelper<TensorEvaluator<ArgType, Device>::CoordAccess> helper;
    return helper(coords, input_strides_, impl_);
  }

  template <int LoadMode>
  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE PacketReturnType
  packet(Index index) const {
    constexpr int kPacketSize =
        internal::unpacket_traits<PacketReturnType>::size;

    EIGEN_STATIC_ASSERT(kPacketSize > 1, YOU_MADE_A_PROGRAMMING_MISTAKE)
    eigen_assert(index + kPacketSize <= dimensions().TotalSize());

    // Find the effective inner-most dimension where padding actually happens.
    int dim = -1;
    if (static_cast<int>(Layout) == static_cast<int>(ColMajor)) {
      for (int k = 0; k < Dims; ++k) {
        if (padding_[k].first != 0 || padding_[k].second != 0) {
          dim = k;
          break;
        }
      }
    } else {
      for (int k = Dims - 1; k >= 0; --k) {
        if (padding_[k].first != 0 || padding_[k].second != 0) {
          dim = k;
          break;
        }
      }
    }

    const Index input_index = ToInputIndex(index);

    // If dim < 0, this means there is no padding at all.
    if (dim < 0) {
      return impl_.template packet<Unaligned>(input_index);
    }

    // If the whole packet lies inside the unpadded region of the effective
    // inner-most padded dimension, the input is contiguous and can be loaded
    // as a packet.
    const Index left = padding_[dim].first * output_strides_[dim];
    const Index right =
        (dimensions_[dim] - padding_[dim].second) * output_strides_[dim];

    const Index index_mod = index % (dimensions_[dim] * output_strides_[dim]);
    if (left <= index_mod && (index_mod + kPacketSize - 1) < right) {
      return impl_.template packet<Unaligned>(input_index);
    }

    // Otherwise fall back to coeff().
    EIGEN_ALIGN_MAX std::remove_const_t<CoeffReturnType> values[kPacketSize];
    values[0] = impl_.coeff(input_index);
    for (int i = 1; i < kPacketSize; ++i) {
      values[i] = coeff(index + i);
    }
    PacketReturnType result = internal::pload<PacketReturnType>(values);
    return result;
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE TensorOpCost
  costPerCoeff(bool vectorized) const {
    constexpr int kPacketSize =
        internal::unpacket_traits<PacketReturnType>::size;

    const double compute_cost = Dims * (7 * TensorOpCost::AddCost<Index>() +
                                        2 * TensorOpCost::MulCost<Index>() +
                                        TensorOpCost::DivCost<Index>());
    return impl_.costPerCoeff(vectorized) +
           TensorOpCost(1, 0, compute_cost, vectorized, kPacketSize);
  }

  EIGEN_DEVICE_FUNC Scalar* data() const { return nullptr; }

 protected:
  using Coords = array<Index, Dims>;

  // Full template specialization is not allowed within non-fully specialized
  // template class. Adding a dummy parameter to make specializations partial.
  template <bool CoordAccess, bool dummy = true>
  struct ReadInputHelper;

  template <bool dummy>
  struct ReadInputHelper<false, dummy> {
    template <typename Eval>
    EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE CoeffReturnType
    operator()(const Coords& coord, const Coords& strides, const Eval& eval) {
      Index index = 0;
      for (int k = 0; k < Dims; ++k) {
        index += coord[k] * strides[k];
      }
      return eval.coeff(index);
    }
  };

  template <bool dummy>
  struct ReadInputHelper<true, dummy> {
    template <typename Eval>
    EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE CoeffReturnType
    operator()(const Coords& coord, const Coords& strides, const Eval& eval) {
      return eval.coeff(coord);
    }
  };

  // Maps an output coordinate in dimension `dim` to the input coordinate it
  // reads from.
  EIGEN_DEVICE_FUNC EIGEN_ALWAYS_INLINE Index ToInputCoord(Index k,
                                                           int dim) const {
    const Index m = impl_.dimensions()[dim];
    k -= padding_[dim].first;
    if (k < 0) {
      // Padding is at most m in circular mode, so one wrap suffices.
      return circular_ ? k + m : 0;
    }
    if (k < m) {
      return k;
    }
    return circular_ ? k - m : m - 1;
  }

  EIGEN_DEVICE_FUNC EIGEN_STRONG_INLINE Index ToInputIndex(Index index) const {
    Index input_index = 0;
    if (static_cast<int>(Layout) == static_cast<int>(ColMajor)) {
      for (int dim = Dims - 1; dim > 0; --dim) {
        const Index k = index / output_strides_[dim];
        index -= k * output_strides_[dim];
        input_index += ToInputCoord(k, dim) * input_strides_[dim];
      }
      input_index += ToInputCoord(index, 0);
    } else {
      for (int dim = 0; dim < Dims - 1; ++dim) {
        const Index k = index / output_strides_[dim];
        index -= k * output_strides_[dim];
        input_index += ToInputCoord(k, dim) * input_strides_[dim];
      }
      input_index += ToInputCoord(index, Dims - 1);
    }

    return input_index;
  }

  TensorEvaluator<ArgType, Device> impl_;
  PaddingDimensions padding_;
  Dimensions dimensions_;
  array<Index, Dims> input_strides_;
  array<Index, Dims> output_strides_;
  bool circular_;
};
}  // namespace Eigen

namespace tensorflow {
namespace functor {

template <typename Device, typename T, typename Tpaddings, int Dims>
struct BoundaryPad {
  void operator()(const Device& device, typename TTypes<T, Dims>::Tensor output,
                  typename TTypes<T, Dims>::ConstTensor input,
                  typename TTypes<Tpaddings>::ConstMatrix padding,
                  BoundaryPadMode mode) {
    MaybeWith32BitIndexing<Device>(
        [&](auto output32, auto input32) {
          // The padding_dims array must use the same index type as the
          // tensor it applies to.
          using Index = typename std::decay_t<decltype(output32)>::Index;

          Eigen::array<Eigen::IndexPair<Index>, Dims> padding_dims;
          for (int i = 0; i < Dims; ++i) {
            padding_dims[i] =
                Eigen::IndexPair<Index>(padding(i, 0), padding(i, 1));
          }

          output32.device(device) = BoundaryPadOp(input32, padding_dims, mode);
        },
        output, input);
  }

  template <typename PaddingDimensions, typename Derived>
  static const Eigen::TensorBoundaryPadOp<PaddingDimensions, const Derived>
  BoundaryPadOp(
      const Eigen::TensorBase<Derived, Eigen::ReadOnlyAccessors>& tensor,
      const PaddingDimensions& padding, BoundaryPadMode mode) {
    return Eigen::TensorBoundaryPadOp<PaddingDimensions, const Derived>(
        static_cast<const Derived&>(tensor), padding, mode);
  }
};

// Folds the gradient of a BoundaryPad op back onto the unpadded region.
template <typename Device, typename T, typename Tpaddings, int Dims>
struct BoundaryPadGrad {
  void operator()(const Device& device, typename TTypes<T, Dims>::Tensor output,
                  typename TTypes<T, Dims>::ConstTensor input,
                  typename TTypes<Tpaddings>::ConstMatrix paddings,
                  BoundaryPadMode mode,
                  typename TTypes<T, Dims>::Tensor scratch) {
    MaybeWith32BitIndexing<Device>(
        [&](auto output32, auto input32, auto scratch32) {
          // The offset and extent arrays must use the same index type as the
          // tensors they slice.
          using Index = typename std::decay_t<decltype(scratch32)>::Index;

          // Copy the gradient input into the scratch buffer.
          scratch32.device(device) = input32;

          Eigen::array<Index, Dims> lhs_offsets;
          Eigen::array<Index, Dims> rhs_offsets;
          Eigen::array<Index, Dims> extents;
          Eigen::DSizes<Index, Dims> edge_extents;

          for (int i = 0; i < Dims; ++i) {
            lhs_offsets[i] = 0;
            rhs_offsets[i] = 0;
            extents[i] = scratch32.dimension(i);
          }

          // As in MirrorPadGrad, dimensions are folded one at a time. When
          // processing dimension i, dimensions 0..i-1 have already been folded
          // so only their central part is touched; dimensions i+1.. still
          // span the full padded extent.
          for (int i = 0; i < Dims; ++i) {
            const Index before = paddings(i, 0);
            const Index after = paddings(i, 1);
            const Index size = output32.dimension(i);

            if (mode == BoundaryPadMode::kCircular) {
              // The range [:before] wraps onto the last `before` input
              // elements, i.e. [size:size + before] in the scratch buffer.
              // Padding never exceeds `size`, so source and destination do
              // not overlap.
              if (before > 0) {
                rhs_offsets[i] = 0;
                lhs_offsets[i] = size;
                extents[i] = before;
                scratch32.slice(lhs_offsets, extents).device(device) +=
                    scratch32.slice(rhs_offsets, extents);
              }
              // The range [-after:] wraps onto the first `after` input
              // elements, i.e. [before:before + after] in the scratch buffer.
              if (after > 0) {
                rhs_offsets[i] = before + size;
                lhs_offsets[i] = before;
                extents[i] = after;
                scratch32.slice(lhs_offsets, extents).device(device) +=
                    scratch32.slice(rhs_offsets, extents);
              }
            } else {
              // Every element of the range [:before] reads the first input
              // element, so its gradient is summed along dimension i and
              // added to scratch position `before`. Likewise [-after:] is
              // summed into position `before + size - 1`.
              const Eigen::array<Index, 1> reduce_dim = {i};
              for (int k = 0; k < Dims; ++k) edge_extents[k] = extents[k];
              edge_extents[i] = 1;
              if (before > 0) {
                rhs_offsets[i] = 0;
                lhs_offsets[i] = before;
                extents[i] = before;
                scratch32.slice(lhs_offsets, edge_extents).device(device) +=
                    scratch32.slice(rhs_offsets, extents)
                        .sum(reduce_dim)
                        .reshape(edge_extents);
              }
              if (after > 0) {
                rhs_offsets[i] = before + size;
                lhs_offsets[i] = before + size - 1;
                extents[i] = after;
                scratch32.slice(lhs_offsets, edge_extents).device(device) +=
                    scratch32.slice(rhs_offsets, extents)
                        .sum(reduce_dim)
                        .reshape(edge_extents);
              }
            }

            lhs_offsets[i] = before;
            rhs_offsets[i] = before;
            extents[i] = size;
          }

          // Copy the central part of the scratch buffer to the output.
          output32.device(device) = scratch32.slice(rhs_offsets, extents);
        },
        output, input, scratch);
  }
};
}  // namespace functor
}  // namespace tensorflow

#endif  // TENSORFLOW_CORE_KERNELS_IMAGE_BOUNDARY_PAD_OP_H_
