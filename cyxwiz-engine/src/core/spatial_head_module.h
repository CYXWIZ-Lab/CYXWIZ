#pragma once

#include <cyxwiz/sequence_lengths.h>
#include <cyxwiz/sequential.h>

#include <memory>

namespace cyxwiz {

// Engine adapter for a graph Flatten at the spatial-to-row boundary. Unlike
// FlattenModule/PermuteModule, spatial input has its batch axis last. Reuses
// the shared row conversion and retains metadata only for backward validation.
class SpatialFlattenModule final : public Module {
public:
  explicit SpatialFlattenModule(std::vector<size_t> sample_shape);
  Tensor Forward(const Tensor &input) override;
  Tensor Backward(const Tensor &gradient) override;
  std::string GetName() const override { return "SpatialFlatten"; }

private:
  std::vector<size_t> sample_shape_;
  size_t features_ = 0;
  size_t batch_size_ = 0;
};

// The 1-D (Conv1D) section's layout boundaries (TOFIX140). Conv1D runs on
// [L,C,N] (batch last); torch's Conv1d runs on [N,C,L].

// Opens the section on the model's input rows: [N, C*L] (or [N,C,L]) in
// torch's channel-major order -> [L,C,N] (torch x.view(N, C, L)).
class SequenceRowsModule final : public Module {
public:
  SequenceRowsModule(size_t length, size_t channels);
  Tensor Forward(const Tensor &input) override;
  Tensor Backward(const Tensor &gradient) override;
  std::string GetName() const override { return "SequenceRows"; }

private:
  size_t length_ = 0;
  size_t channels_ = 0;
  std::vector<size_t> input_shape_;
};

// Opens the section after an Embedding: [N,L,E] -> [L,E,N]
// (torch x.transpose(1, 2) before Conv1d).
class SequenceChannelsLastModule final : public Module {
public:
  Tensor Forward(const Tensor &input) override;
  Tensor Backward(const Tensor &gradient) override;
  std::string GetName() const override { return "SequenceChannelsLast"; }
};

// Ends the section with Flatten: [L,C,N] -> [N, C*L] rows in torch's
// channel-major order (torch.flatten of [N,C,L]).
class SequenceFlattenModule final : public Module {
public:
  Tensor Forward(const Tensor &input) override;
  Tensor Backward(const Tensor &gradient) override;
  std::string GetName() const override { return "SequenceFlatten"; }

private:
  std::vector<size_t> input_shape_;
};

// Flatten on a Conv1D's steps in a graph that branches (TOFIX251 251.20a):
// [N,L,C] -> the same [N, C*L] rows. It reads the rows' lengths: the steps
// after a row's own are written as 0 and get no gradient, so the rows never
// depend on the padding. A module of its own, because a saved chain counts
// its length readers and its Flatten is none.
class SequenceStepsFlattenModule final : public Module, public WindowedSequenceLengthReader {
public:
  Tensor Forward(const Tensor &input) override;
  Tensor Backward(const Tensor &gradient) override;
  std::string GetName() const override { return "SequenceFlatten(batch first)"; }

private:
  std::vector<size_t> input_shape_;
  std::shared_ptr<const SequenceLengths> forward_lengths_;
};

} // namespace cyxwiz
