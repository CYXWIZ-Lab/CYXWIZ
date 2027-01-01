// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

#include "api_export.h"
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <string>
#include <vector>
#include <memory>
#include <initializer_list>

namespace af {
    class array;
}

namespace cyxwiz {
    class Device;
}

namespace cyxwiz {

class TensorHostBuffer;

enum class DataType {
    Float32 = 0,
    Float64 = 1,
    Int32 = 2,
    Int64 = 3,
    UInt8 = 4
};

class CYXWIZ_API Tensor {
public:
    // Constructors
    Tensor();
    Tensor(const std::vector<size_t>& shape, DataType dtype = DataType::Float32);
    Tensor(const std::vector<size_t>& shape, const void* data, DataType dtype = DataType::Float32);
    // Construct from ArrayFire array (takes ownership)
    explicit Tensor(const af::array& arr);
    ~Tensor();

    // Copy/Move
    Tensor(const Tensor& other);
    Tensor(Tensor&& other) noexcept;
    Tensor& operator=(const Tensor& other);
    Tensor& operator=(Tensor&& other) noexcept;

    // Shape and metadata
    const std::vector<size_t>& Shape() const { return shape_; }
    size_t NumElements() const;
    size_t NumBytes() const;
    DataType GetDataType() const { return dtype_; }
    int NumDimensions() const { return static_cast<int>(shape_.size()); }
    // True when ReadData can use existing host storage without a device transfer.
    bool HasCurrentHostData() const noexcept { return host_current_ && host_buffer_ != nullptr; }

    // Explicit host access. ReadData preserves a current device copy;
    // MutableData invalidates it because the caller may modify host memory.
    // The typed forms throw when T is not the tensor's data type (float for
    // Float32, double, int32_t, int64_t, uint8_t).
    const void* ReadData() const;
    void* MutableData();
    template<typename T>
    const T* ReadData() const { EnsureDataType<T>(); return static_cast<const T*>(ReadData()); }
    template<typename T>
    T* MutableData() { EnsureDataType<T>(); return static_cast<T*>(MutableData()); }

    // Compatibility aliases. New code should use explicit host access.
    void* Data();
    const void* Data() const;
    template<typename T>
    T* Data() { EnsureDataType<T>(); return static_cast<T*>(Data()); }
    template<typename T>
    const T* Data() const { EnsureDataType<T>(); return static_cast<const T*>(Data()); }

    // Moves the values to the host's memory and lets the device's copy go (a
    // read keeps both). The next device access brings them back. Laying them
    // out takes one more copy on the device for a moment.
    void MoveToHost();
    // Moves the values to the active device, laid out as GetSemanticArray gives
    // them, and lets the host's copy go. Takes one more copy there for a moment.
    void MoveToDevice();

    // Device metadata
    Device* GetDevice() const { return device_; }

    // ArrayFire array access (creates if needed, syncs from CPU data)
    af::array GetArray() const;
    // 2D row-major Tensor view as semantic ArrayFire [rows, cols].
    af::array GetArrayRowMajor2D() const;
    // 3D row-major Tensor view as semantic ArrayFire [dim0, dim1, dim2].
    af::array GetArrayRowMajor3D() const;
    // 4D row-major Tensor view as semantic ArrayFire [dim0, dim1, dim2, dim3].
    af::array GetArrayRowMajor4D() const;
    // Rank-aware semantic view: row-major for rank 2/3/4, native otherwise.
    af::array GetSemanticArray() const;
    // Set from ArrayFire array, keeping device data resident until host data is requested.
    void SetFromArray(const af::array& arr);
    // Set from semantic row-major ArrayFire views, keeping device data resident.
    void SetFromArrayRowMajor2D(const af::array& arr);
    void SetFromArrayRowMajor3D(const af::array& arr);
    void SetFromArrayRowMajor4D(const af::array& arr);
    // Store a semantic ArrayFire result with an explicit logical shape.
    void SetFromSemanticArray(
        const af::array& arr,
        std::vector<size_t> semantic_shape);
    // Build a row-major 2D Tensor from semantic ArrayFire [rows, cols].
    static Tensor FromArrayRowMajor2D(const af::array& arr);
    // Build a row-major 3D Tensor from semantic ArrayFire [dim0, dim1, dim2].
    static Tensor FromArrayRowMajor3D(const af::array& arr);
    // Build a row-major 4D Tensor from semantic ArrayFire [dim0, dim1, dim2, dim3].
    static Tensor FromArrayRowMajor4D(const af::array& arr);
    static Tensor FromSemanticArray(
        const af::array& arr,
        std::vector<size_t> semantic_shape);
    // Row-major storage order as a 1-D ArrayFire array, for any rank. Ranks
    // above 4 live on the device through this view; ops collapse neighbouring
    // dimensions to fit ArrayFire's four.
    af::array GetRowMajorFlatArray() const;
    void SetFromRowMajorFlatArray(const af::array& flat, std::vector<size_t> shape);
    static Tensor FromRowMajorFlatArray(const af::array& flat, std::vector<size_t> shape);

    // Operations
    Tensor Clone() const;
    Tensor Reshape(const std::vector<size_t>& new_shape) const;
    Tensor View(const std::vector<size_t>& new_shape) const;
    Tensor Squeeze() const;
    Tensor Squeeze(int dim) const;
    Tensor Unsqueeze(int dim) const;
    Tensor Flatten() const;
    Tensor Flatten(int start_dim, int end_dim = -1) const;
    Tensor Transpose() const;
    Tensor Transpose(int dim0, int dim1) const;
    Tensor Permute(const std::vector<int>& dims) const;

    // Indexing and slicing
    float At(size_t idx) const;
    float At(size_t i, size_t j) const;
    float At(size_t i, size_t j, size_t k) const;
    float At(size_t i, size_t j, size_t k, size_t l) const;
    void Set(size_t idx, float value);
    void Set(size_t i, size_t j, float value);
    void Set(size_t i, size_t j, size_t k, float value);
    void Set(size_t i, size_t j, size_t k, size_t l, float value);
    template<typename T>
    T AtAs(size_t idx) const {
        EnsureDataType<T>();
        if (idx >= NumElements()) {
            throw std::out_of_range("Tensor::AtAs: index out of range");
        }
        return ReadData<T>()[idx];
    }
    template<typename T>
    T AtAs(size_t i, size_t j) const {
        return AtAs<T>(CheckedTypedLinearIndex({i, j}));
    }
    template<typename T>
    T AtAs(size_t i, size_t j, size_t k) const {
        return AtAs<T>(CheckedTypedLinearIndex({i, j, k}));
    }
    template<typename T>
    T AtAs(size_t i, size_t j, size_t k, size_t l) const {
        return AtAs<T>(CheckedTypedLinearIndex({i, j, k, l}));
    }
    template<typename T>
    void SetAs(size_t idx, T value) {
        EnsureDataType<T>();
        if (idx >= NumElements()) {
            throw std::out_of_range("Tensor::SetAs: index out of range");
        }
        MutableData<T>()[idx] = value;
    }
    template<typename T>
    void SetAs(size_t i, size_t j, T value) {
        SetAs<T>(CheckedTypedLinearIndex({i, j}), value);
    }
    template<typename T>
    void SetAs(size_t i, size_t j, size_t k, T value) {
        SetAs<T>(CheckedTypedLinearIndex({i, j, k}), value);
    }
    template<typename T>
    void SetAs(size_t i, size_t j, size_t k, size_t l, T value) {
        SetAs<T>(CheckedTypedLinearIndex({i, j, k, l}), value);
    }
    Tensor Slice(int dim, int start, int end = -1, int step = 1) const;
    Tensor IndexSelect(int dim, const std::vector<int>& indices) const;

    // Concatenation and splitting
    static Tensor Cat(const std::vector<Tensor>& tensors, int dim = 0);
    static Tensor Stack(const std::vector<Tensor>& tensors, int dim = 0);
    std::vector<Tensor> Split(int split_size, int dim = 0) const;
    std::vector<Tensor> Split(const std::vector<int>& sizes, int dim = 0) const;
    std::vector<Tensor> Chunk(int chunks, int dim = 0) const;

    // Reductions
    Tensor Sum() const;
    Tensor Sum(int dim, bool keepdim = false) const;
    Tensor Mean() const;
    Tensor Mean(int dim, bool keepdim = false) const;
    Tensor Max() const;
    Tensor Max(int dim, bool keepdim = false) const;
    Tensor Min() const;
    Tensor Min(int dim, bool keepdim = false) const;
    Tensor Prod() const;
    Tensor Prod(int dim, bool keepdim = false) const;
    // Population variance/stddev remain the compatibility default
    // (correction=0). The named global overloads avoid ambiguity with the
    // existing Var(dim)/Std(dim) APIs.
    Tensor Var() const;
    Tensor VarWithCorrection(int64_t correction) const;
    Tensor Var(int dim, bool keepdim = false) const;
    Tensor Var(int dim, bool keepdim, int64_t correction) const;
    Tensor Std() const;
    Tensor StdWithCorrection(int64_t correction) const;
    Tensor Std(int dim, bool keepdim = false) const;
    Tensor Std(int dim, bool keepdim, int64_t correction) const;

    // Math operations follow PyTorch right-aligned broadcasting and promotion
    // over the public dtypes. Division of integral tensors and operations with
    // a float scalar produce Float32 (Float64 inputs remain Float64).
    Tensor operator+(const Tensor& other) const;
    Tensor operator-(const Tensor& other) const;
    Tensor operator*(const Tensor& other) const;
    Tensor operator/(const Tensor& other) const;
    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;
    Tensor Pow(float exponent) const;
    Tensor Pow(const Tensor& exponent) const;
    Tensor Sqrt() const;
    Tensor Exp() const;
    Tensor Log() const;
    // Element-wise sine and cosine in radians; integer inputs give Float32,
    // as PyTorch promotes them.
    Tensor Sin() const;
    Tensor Cos() const;
    Tensor Abs() const;
    Tensor Sign() const;
    Tensor Clip(float min_val, float max_val) const;
    Tensor operator-() const;

    // Linear algebra
    Tensor Dot(const Tensor& other) const;
    Tensor BatchMatMul(const Tensor& other) const;

    // Comparisons return UInt8 masks with 1 for true and 0 for false.
    Tensor operator>(const Tensor& other) const;
    Tensor operator>(float scalar) const;
    Tensor operator>=(const Tensor& other) const;
    Tensor operator>=(float scalar) const;
    Tensor operator<(const Tensor& other) const;
    Tensor operator<(float scalar) const;
    Tensor operator<=(const Tensor& other) const;
    Tensor operator<=(float scalar) const;
    Tensor operator==(const Tensor& other) const;
    Tensor operator==(float scalar) const;
    Tensor operator!=(const Tensor& other) const;
    Tensor operator!=(float scalar) const;

    // Logical operations treat zero as false and nonzero as true.
    Tensor operator&&(const Tensor& other) const;
    Tensor operator||(const Tensor& other) const;
    Tensor operator!() const;

    // Broadcasting
    static bool IsBroadcastable(const std::vector<size_t>& shape1,
                                const std::vector<size_t>& shape2);
    static std::vector<size_t> BroadcastShape(const std::vector<size_t>& shape1,
                                              const std::vector<size_t>& shape2);
    Tensor BroadcastTo(const std::vector<size_t>& target_shape) const;
    Tensor Expand(const std::vector<size_t>& target_shape) const;

    // Static factory methods
    static Tensor Zeros(const std::vector<size_t>& shape, DataType dtype = DataType::Float32);
    static Tensor Ones(const std::vector<size_t>& shape, DataType dtype = DataType::Float32);
    static Tensor Random(const std::vector<size_t>& shape, DataType dtype = DataType::Float32);
    static Tensor RandomSeeded(const std::vector<size_t>& shape, uint64_t seed,
                               DataType dtype = DataType::Float32);
    static Tensor RangeN(const std::vector<size_t>& shape, DataType dtype = DataType::Float32);

private:
    template<typename>
    struct AlwaysFalse : std::false_type {};

    template<typename T>
    static constexpr DataType NativeDataType() {
        if constexpr (std::is_same_v<T, float>) {
            return DataType::Float32;
        } else if constexpr (std::is_same_v<T, double>) {
            return DataType::Float64;
        } else if constexpr (std::is_same_v<T, int32_t>) {
            return DataType::Int32;
        } else if constexpr (std::is_same_v<T, int64_t>) {
            return DataType::Int64;
        } else if constexpr (std::is_same_v<T, uint8_t>) {
            return DataType::UInt8;
        } else {
            static_assert(AlwaysFalse<T>::value, "Unsupported Tensor accessor type");
        }
    }

    static const char* DataTypeName(DataType dtype) {
        switch (dtype) {
            case DataType::Float32: return "Float32 (float)";
            case DataType::Float64: return "Float64 (double)";
            case DataType::Int32: return "Int32 (int32_t)";
            case DataType::Int64: return "Int64 (int64_t)";
            case DataType::UInt8: return "UInt8 (uint8_t)";
        }
        return "unknown";
    }

    template<typename T>
    void EnsureDataType() const {
        if (dtype_ != NativeDataType<T>()) {
            throw std::runtime_error(std::string("Tensor typed access as ") + DataTypeName(NativeDataType<T>()) +
                                     " on a " + DataTypeName(dtype_) + " tensor");
        }
    }

    size_t CheckedTypedLinearIndex(std::initializer_list<size_t> indices) const {
        if (indices.size() != shape_.size()) {
            throw std::runtime_error("Tensor typed accessor rank mismatch");
        }

        size_t stride = NumElements();
        size_t linear = 0;
        size_t axis = 0;
        for (size_t index : indices) {
            const size_t dim = shape_[axis];
            if (index >= dim) {
                throw std::out_of_range("Tensor typed accessor index out of range");
            }
            stride /= dim;
            linear += index * stride;
            axis++;
        }
        return linear;
    }

    std::vector<size_t> shape_;
    DataType dtype_;
    Device* device_;
    mutable std::unique_ptr<TensorHostBuffer> host_buffer_;
    enum class TensorDeviceLayout {
        None,
        ArrayFireNative,
        RowMajor2D,
        RowMajor3D,
        RowMajor4D,
        RowMajorFlat  // 1-D, row-major storage order, any rank
    };

    mutable std::unique_ptr<af::array> af_array_;
    mutable bool host_current_;
    mutable bool device_current_;
    mutable TensorDeviceLayout device_layout_ = TensorDeviceLayout::None;

    void EnsureHostCurrent() const;
    void MarkHostModified() const;
};

} // namespace cyxwiz
