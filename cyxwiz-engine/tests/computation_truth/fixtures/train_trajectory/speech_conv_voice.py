# The model below reads what these steps make of the recordings. The code does not do them; a setting that is not
# named has its default.
# - Mel Spectrogram 'Mel': n_fft = 256, hop_length = 128, n_mels = 12
# Auto-generated PyTorch model from CyxWiz Node Editor
# Generated at: (not stamped)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import numpy as np

def masked_loss(criterion, output, target, lengths, reduction='mean'):
    """criterion with reduction='none'; only each row's first lengths[b] steps count."""
    steps = torch.arange(target.shape[1], device=target.device)
    mask = (steps[None, :] < lengths.to(target.device)[:, None]).to(output.dtype)
    mask = mask.view(mask.shape + (1,) * (output.dim() - 2))
    per_element = criterion(output, target.view_as(output).to(output.dtype)) * mask
    if reduction == 'sum':
        return per_element.sum()
    return per_element.sum() / (mask.sum() * output[0, 0].numel())

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-np.log(10000.0) / d_model))
        encoding = torch.zeros(1, max_len, d_model)
        encoding[0, :, 0::2] = torch.sin(position * div_term)
        encoding[0, :, 1::2] = torch.cos(position * div_term[:encoding[0, :, 1::2].shape[-1]])
        self.register_buffer('encoding', encoding)

    def forward(self, x):
        if x.size(1) > self.encoding.size(1):
            raise ValueError('sequence length exceeds max_sequence_length')
        return x + self.encoding[:, :x.size(1), :]

def configure_ffn_dropout(block, probability):
    block.dropout.p = probability
    return block

class CausalTransformerDecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.1, norm_first=False, ffn_dropout=0.0):
        super().__init__()
        self.block = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_feedforward, dropout=dropout, batch_first=True, norm_first=norm_first)
        self.block.dropout.p = ffn_dropout

    def forward(self, x):
        causal_mask = torch.triu(torch.ones(x.size(1), x.size(1), device=x.device, dtype=torch.bool), diagonal=1)
        return self.block(x, src_mask=causal_mask)

class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).square()

class ConfigurableAttention(nn.Module):
    # Self-attention with the CyxWiz options; returns (output, None) like nn.MultiheadAttention (key/value args unused).
    def __init__(self, d_model, nhead, dropout=0.0, bias=True, num_kv_heads=0, causal=True, qk_norm=False,
                 norm_eps=1e-5, position_encoding='none', rope_base=10000.0, rope_fraction=1.0,
                 sliding_window=0, logit_softcap=0.0):
        super().__init__()
        self.nhead, self.kv_heads, self.head_dim = nhead, num_kv_heads or nhead, d_model // nhead
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(d_model, self.kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        # QK-norm: per-head RMSNorm of queries and keys before the scores (OLMo 2, Gemma 3, Qwen3)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps) if qk_norm else None
        self.causal, self.position_encoding, self.rope_base = causal, position_encoding, rope_base
        self.rope_dims = int(rope_fraction * self.head_dim / 2 + 1e-6) * 2
        self.sliding_window, self.logit_softcap, self.dropout = sliding_window, logit_softcap, nn.Dropout(dropout)

    def _rotary(self, x):
        # half-split RoPE on the first rope_dims features: x*cos + rotate_half(x)*sin, base^(-2i/rope_dims)
        seq, dim = x.size(-2), self.rope_dims
        inv_freq = self.rope_base ** (-torch.arange(0, dim, 2, device=x.device, dtype=x.dtype) / dim)
        angle = torch.arange(seq, device=x.device, dtype=x.dtype)[:, None] * inv_freq[None, :]
        cos, sin = torch.cat([angle.cos(), angle.cos()], -1), torch.cat([angle.sin(), angle.sin()], -1)
        rot, rest = x[..., :dim], x[..., dim:]
        x1, x2 = rot[..., :dim // 2], rot[..., dim // 2:]
        return torch.cat([rot * cos + torch.cat([-x2, x1], -1) * sin, rest], -1)

    def _alibi_slopes(self):
        # Press et al. 2022, including head counts that are not a power of two
        power_of_two = lambda n: [(2.0 ** (-8.0 / n)) ** i for i in range(1, n + 1)]
        closest = 2 ** math.floor(math.log2(self.nhead))
        return power_of_two(closest) + power_of_two(2 * closest)[0::2][:self.nhead - closest]

    def forward(self, x, key=None, value=None, need_weights=False, key_padding_mask=None):
        batch, seq, width = x.shape
        q = self.q_proj(x).view(batch, seq, self.nhead, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, seq, self.kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            q, k = self.q_norm(q), self.k_norm(k)
        if self.position_encoding == 'rope':
            q, k = self._rotary(q), self._rotary(k)
        groups = self.nhead // self.kv_heads
        k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        if self.logit_softcap > 0:
            scores = self.logit_softcap * torch.tanh(scores / self.logit_softcap)
        pos = torch.arange(seq, device=x.device)
        if self.position_encoding == 'alibi':
            slopes = torch.tensor(self._alibi_slopes(), device=x.device, dtype=x.dtype)
            scores = scores + slopes[:, None, None] * (pos[None, :] - pos[:, None]).to(x.dtype)
        if self.causal:
            hidden = pos[None, :] > pos[:, None]
            if self.sliding_window > 0:
                hidden = hidden | (pos[:, None] - pos[None, :] >= self.sliding_window)
            scores = scores.masked_fill(hidden, float('-inf'))
        if key_padding_mask is not None:  # True: a pad key, no attention
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float('-inf'))
        context = self.dropout(torch.softmax(scores, -1)) @ v
        return self.out_proj(context.transpose(1, 2).reshape(batch, seq, width)), None

class ConfigurableCausalDecoderBlock(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=2048, dropout=0.0, norm_first=False, ffn_dropout=0.0,
                 norm_type='layer_norm', norm_eps=1e-5, ffn_type='mlp', ffn_activation='relu', ffn_bias=True,
                 position_encoding='external', rope_base=10000.0, attention_bias=True, qk_norm=False,
                 rope_fraction=1.0, block_layout='sequential', sandwich_norm=False, residual_init_scale=1.0,
                 attn_logit_softcap=0.0, sliding_window=0, num_kv_heads=0):
        super().__init__()
        self.norm_first, self.parallel = norm_first, block_layout == 'parallel'
        self.self_attn = ConfigurableAttention(d_model, nhead, dropout, attention_bias, num_kv_heads, True, qk_norm,
                                               norm_eps, 'none' if position_encoding == 'external' else position_encoding,
                                               rope_base, rope_fraction, sliding_window, attn_logit_softcap)
        make_norm = (lambda: nn.RMSNorm(d_model, eps=norm_eps)) if norm_type == 'rms_norm' else (lambda: nn.LayerNorm(d_model, eps=norm_eps))
        self.norm1 = make_norm()
        self.norm2 = None if self.parallel else make_norm()  # parallel blocks share norm1
        # sandwich norm (Gemma 2/3): also normalize each sub-layer output before the residual add
        self.post_attn_norm = make_norm() if sandwich_norm else None
        self.post_ffn_norm = make_norm() if sandwich_norm else None
        self.linear1 = nn.Linear(d_model, dim_feedforward, bias=ffn_bias)  # up
        self.linear2 = nn.Linear(dim_feedforward, d_model, bias=ffn_bias)  # down
        self.gate = nn.Linear(d_model, dim_feedforward, bias=ffn_bias) if ffn_type == 'gated' else None
        self.act = {'relu': nn.ReLU(), 'gelu': nn.GELU(approximate='tanh'), 'gelu_exact': nn.GELU(), 'silu': nn.SiLU(),
                    'mish': nn.Mish(), 'elu': nn.ELU(), 'selu': nn.SELU(), 'leaky_relu': nn.LeakyReLU(0.01),
                    'sigmoid': nn.Sigmoid(), 'tanh': nn.Tanh(), 'hardswish': nn.Hardswish(),
                    'squared_relu': SquaredReLU()}[ffn_activation]
        self.dropout1, self.dropout3, self.ffn_dropout = nn.Dropout(dropout), nn.Dropout(dropout), nn.Dropout(ffn_dropout)
        if residual_init_scale != 1.0:
            with torch.no_grad():  # GPT-2 style scaled init of the residual output projections
                self.self_attn.out_proj.weight.mul_(residual_init_scale)
                self.linear2.weight.mul_(residual_init_scale)

    def _ffn(self, x):
        hidden = self.act(self.gate(x)) * self.linear1(x) if self.gate is not None else self.act(self.linear1(x))
        return self.linear2(self.ffn_dropout(hidden))

    def forward(self, x):
        attend = lambda h: self.self_attn(h)[0]
        if self.parallel:
            h = self.norm1(x)
            return x + self.dropout1(attend(h)) + self.dropout3(self._ffn(h))
        if self.post_attn_norm is not None:
            x = x + self.dropout1(self.post_attn_norm(attend(self.norm1(x))))
            return x + self.dropout3(self.post_ffn_norm(self._ffn(self.norm2(x))))
        if self.norm_first:
            x = x + self.dropout1(attend(self.norm1(x)))
            return x + self.dropout3(self._ffn(self.norm2(x)))
        x = self.norm1(x + self.dropout1(attend(x)))
        return self.norm2(x + self.dropout3(self._ffn(x)))

class LearnedPositionalEncoding(nn.Module):
    # GPT-2 learned absolute positions: x + weight[:seq_len]
    def __init__(self, d_model, max_len=512):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(max_len, d_model) * 0.02)

    def forward(self, x):
        return x + self.weight[:x.size(1)]

class LengthRegulator(nn.Module):
    # FastSpeech's length regulator, as the Engine computes it: token t of row b repeated durations[b, t] times, by
    # one alignment matrix [batch, frames, tokens] and one batched matmul (its backward carries the frames' gradient
    # to the tokens). Training reads the durations (whole frames, 0 on padded tokens); Speak (durations None) reads
    # the duration head: max(1, floor(frames x duration_scale + 0.5)) on each real token, 0 after the text (halves
    # round up, as the Engine rounds them, not to even).
    def __init__(self, predicted_form='log1p', duration_scale=1.0):
        super().__init__()
        self.predicted_form, self.duration_scale = predicted_form, duration_scale

    def speak_durations(self, predicted, token_lengths=None):
        p = predicted.reshape(predicted.size(0), predicted.size(1)).float()
        frames = torch.expm1(p) if self.predicted_form == 'log1p' else p
        frames = torch.floor(frames * self.duration_scale + 0.5).clamp(min=1.0)
        if token_lengths is not None:
            real = torch.arange(frames.size(1), device=frames.device)[None, :] < token_lengths.to(frames.device)[:, None]
            frames = torch.where(real, frames, 0.0)
        return frames.long()

    def forward(self, encodings, durations=None, predicted=None, token_lengths=None, max_frames=None):
        # The frames [batch, frames, features] and each row's own frames (its sum of durations, cut at the frame
        # count): the frame count is max_frames (the recordings' padded length), else the longest row's sum.
        if durations is None:
            durations = self.speak_durations(predicted, token_lengths)
        durations = durations.to(encodings.device).long()
        end = durations.cumsum(1)
        frames = max(int(end[:, -1].max()), 1) if max_frames is None else max_frames
        steps = torch.arange(frames, device=encodings.device)[None, :, None]
        alignment = ((steps >= (end - durations)[:, None, :]) & (steps < end[:, None, :])).to(encodings.dtype)
        return torch.bmm(alignment, encodings), end[:, -1].clamp(0, frames).cpu()

class MonotonicAlignment(nn.Module):
    # Monotonic alignment search (Glow-TTS / VITS / Grad-TTS) as the Engine computes it, with no gradient (an
    # argmax). The score of frame j under token t is Grad-TTS's unit-variance Gaussian log-likelihood in float32;
    # the path starts on the first token at the first frame, ends on each row's last token at its last frame and
    # moves on by at most one token a frame, a tie staying on the token. Returns each token's frames [batch, tokens],
    # 0 on padded tokens; each row's sum is its frames.
    def forward(self, means, frames, token_lengths=None, frame_lengths=None):
        with torch.no_grad():
            mu, y = means.float(), frames.float()
            score = ((-0.5 * (y * y).sum(2))[:, :, None] + torch.bmm(y, mu.transpose(1, 2))
                     + (-0.5 * (mu * mu).sum(2))[:, None, :] + (-0.5 * mu.size(2) * math.log(2.0 * math.pi)))
            return self.best_path(score, token_lengths, frame_lengths)

    @staticmethod
    def best_path(score, token_lengths=None, frame_lengths=None):
        # score [batch, frames, tokens] float32, each row cropped to its own tokens and frames (None: all)
        batch, steps, tokens = score.shape
        token = torch.arange(tokens, device=score.device)[None, :].expand(batch, tokens)
        value = torch.where(token == 0, 0.0, -1e9)  # before the first frame: on the first token
        moves = torch.zeros(batch, steps, tokens, dtype=torch.bool, device=score.device)
        for j in range(steps):
            prev = torch.cat([torch.full_like(value[:, :1], -1e9), value[:, :-1]], 1)  # from the token before
            moves[:, j] = prev > value  # strict: a tie stays on the token
            value = torch.where(token <= j, score[:, j] + torch.maximum(value, prev), -1e9)
        rows = torch.arange(batch, device=score.device)
        own_frames = torch.full((batch,), steps, device=score.device) if frame_lengths is None else frame_lengths.to(score.device)
        index = (torch.full((batch,), tokens, device=score.device) if token_lengths is None
                 else token_lengths.to(score.device).long()) - 1
        durations = torch.zeros(batch, tokens, dtype=torch.long, device=score.device)
        for j in range(steps - 1, -1, -1):  # back from each row's last token at its last frame
            active = own_frames > j
            durations[rows, index] += active.long()
            index = index - (moves[rows, j, index] & (index > 0) & active).long()
        return durations

def past_steps(x, lengths):
    """[batch, steps], True after each row's own steps of x [batch, steps, features]."""
    return torch.arange(x.size(1), device=x.device)[None, :] >= lengths.to(x.device)[:, None]

class GeneratedModel(nn.Module):
    def __init__(self):
        super(GeneratedModel, self).__init__()
        self.layer0 = nn.Embedding(num_embeddings=64, embedding_dim=8)
        self.layer1 = nn.Embedding(num_embeddings=3, embedding_dim=8)
        self.layer2 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0, batch_first=True, norm_first=False), 0)
        self.layer3 = nn.LazyConv1d(out_channels=8, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True)
        self.layer4 = nn.LazyConv1d(out_channels=8, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True)
        self.layer5 = nn.LayerNorm(normalized_shape=[8], eps=1e-5, elementwise_affine=True)
        self.layer6 = nn.LazyLinear(12)
        self.layer7 = nn.LazyConv1d(out_channels=6, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True)
        self.layer8 = MonotonicAlignment()
        self.layer9 = LengthRegulator(predicted_form='log1p', duration_scale=1.0)
        self.layer10 = nn.LayerNorm(normalized_shape=[6], eps=1e-5, elementwise_affine=True)
        self.layer11 = nn.LazyLinear(1)
        self.layer12 = LengthRegulator(predicted_form='log1p', duration_scale=1.0)
        self.layer13 = configure_ffn_dropout(nn.TransformerEncoderLayer(d_model=8, nhead=2, dim_feedforward=16, dropout=0, batch_first=True, norm_first=False), 0)
        self.layer14 = nn.LazyConv1d(out_channels=8, kernel_size=5, stride=1, padding=2, dilation=1, groups=1, bias=True)
        self.layer15 = nn.LazyConv1d(out_channels=8, kernel_size=5, stride=1, padding=2, dilation=1, groups=1, bias=True)
        self.layer16 = nn.LayerNorm(normalized_shape=[8], eps=1e-5, elementwise_affine=True)
        self.layer17 = nn.LazyLinear(12)

    def forward(self, text, speaker, audio, audio_lengths=None):
        # One argument per part of the Data Input, in pin order, as the Engine's batches give them (a part after a feature node: its features)
        # Each text row's real tokens: padded at the end with 0 (the Engine reads the same lengths)
        text_lengths = (text != 0).sum(dim=1).clamp(min=1).cpu()
        text_key_padding = torch.arange(text.size(1), device=text.device)[None, :] >= text_lengths.to(text.device)[:, None]  # True: a pad key, no attention
        # Each audio row's own steps: padded at the end to the batch's longest, and the batch carries each row's length (the Engine reads the same lengths); None: every step is real
        audio_lengths = torch.full((audio.size(0),), audio.size(1), dtype=torch.long) if audio_lengths is None else audio_lengths.cpu()
        x = text
        x = self.layer0(x)
        v6 = x
        x = audio
        v7 = x
        x = speaker
        x = self.layer1(x)
        x = x.unsqueeze(1)  # the node's dim 0, counted after the batch
        v17 = x
        x = v6 + v17
        x = self.layer2(x, src_key_padding_mask=text_key_padding)
        v19 = x
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer3(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)
        x = F.relu(x)
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer4(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)
        v23 = x
        x = v19 + v23
        x = self.layer5(x)
        v24 = x
        x = self.layer6(x)
        v8 = x
        x = v24
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer7(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, text_lengths)[..., None], 0.0)
        v31 = x
        x = self.layer8(v8, v7, text_lengths, audio_lengths)  # each character's frames, found with no gradient
        v9 = x
        x = v31
        x = F.relu(x)
        v32 = x
        x, _ = self.layer9(v8, v9, None, text_lengths, max_frames=audio.size(1))  # each character's vector repeated by its durations
        v10 = x
        x = v32
        x = self.layer10(x)
        x = self.layer11(x)
        v14 = x
        x, v12_lengths = self.layer12(v24, v9, v14, text_lengths, max_frames=audio.size(1))  # each character's vector repeated by its durations
        v12_key_padding = torch.arange(x.size(1), device=x.device)[None, :] >= v12_lengths.to(x.device)[:, None]  # True: a frame past the row's own, no attention
        x = self.layer13(x, src_key_padding_mask=v12_key_padding)
        v25 = x
        x = x.masked_fill(past_steps(x, v12_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer14(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, v12_lengths)[..., None], 0.0)
        x = F.relu(x)
        x = x.masked_fill(past_steps(x, v12_lengths)[..., None], 0.0)  # the padding after each row's own steps
        x = self.layer15(x.transpose(1, 2)).transpose(1, 2)  # over [batch, channels, steps]
        x = x.masked_fill(past_steps(x, v12_lengths)[..., None], 0.0)
        v29 = x
        x = v25 + v29
        x = self.layer16(x)
        x = self.layer17(x)
        return x, v10, v14, v9  # one prediction per loss, in the losses' order, then the durations each aligner made (a loss's target)

# Training setup
if __name__ == '__main__':
    # Create model
    model = GeneratedModel()
    print(model)

    # Losses (from the graph's loss nodes, in their order) and optimizer (from its optimizer node)
    criterion_head1 = nn.L1Loss(reduction='none')
    criterion_head2 = nn.MSELoss(reduction='none')
    criterion_head3 = nn.MSELoss(reduction='none')
    optimizer = optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=0)

    # TODO: Add your training data here
    # Example training loop:
    # for epoch in range(num_epochs):
    #     for batch_idx, (text, speaker, audio, audio_lengths) in enumerate(train_loader):
    #         optimizer.zero_grad()
    #         head1_pred, head2_pred, head3_pred, aligned_durations = model(text, speaker, audio, audio_lengths)
    #         aligned_durations_lengths = (text != 0).sum(dim=1).clamp(min=1)  # one per character: the text's lengths
    #         aligned_durations = torch.log1p(aligned_durations.float())  # Targets: log(1 + target)
    #         loss = 1 * masked_loss(criterion_head1, head1_pred, audio, audio_lengths, 'mean') + 1 * masked_loss(criterion_head2, head2_pred, audio, audio_lengths, 'mean') + 0.1 * masked_loss(criterion_head3, head3_pred, aligned_durations, aligned_durations_lengths, 'mean')
    #         loss.backward()
    #         optimizer.step()
