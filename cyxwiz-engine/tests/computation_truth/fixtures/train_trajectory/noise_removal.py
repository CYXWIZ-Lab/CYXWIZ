# The model below reads what these steps make of the recordings. The code does not do them; a setting that is not
# named has its default.
# - Audio Augmentation 'Noise': applies_to = all, noise_probability = 1, snr_min_db = 0, snr_max_db = 5, freq_mask_probability = 0, time_mask_probability = 0
# - Spectrogram 'Spectrum': n_fft = 32, win_length = 32, hop_length = 8, scale = log
# Auto-generated PyTorch model from CyxWiz Node Editor
# Generated at: (not stamped)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import math
import numpy as np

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

class ApplyMask(nn.Module):
    # The model's mask on the noisy sound's spectrum, and back to sound, as the Engine computes it: each clip over its own
    # samples, 0 after them. mask: [batch, frames, bins], or twice the bins for a complex one (each bin's real part, then
    # each imaginary part); sound: [batch, samples, 1]. Returns the cleaned sound in the same shape.
    def __init__(self, n_fft, win_length, hop_length, window='hann', center=True, pad_mode='reflect', complex_mask=False):
        super().__init__()
        make = {'hann': torch.hann_window, 'hamming': torch.hamming_window, 'rectangular': torch.ones}[window]
        self.register_buffer('window', make(win_length), persistent=False)
        self.frames = dict(n_fft=n_fft, hop_length=hop_length, win_length=win_length, center=center)
        self.pad_mode, self.complex_mask = pad_mode, complex_mask

    def forward(self, mask, sound, sound_lengths=None):
        cleaned = torch.zeros_like(sound)
        for b in range(sound.size(0)):
            own = sound.size(1) if sound_lengths is None else int(sound_lengths[b])
            window = self.window.to(sound.dtype)
            spectrum = torch.stft(sound[b, :own, 0], window=window, pad_mode=self.pad_mode, return_complex=True, **self.frames)
            factor = mask[b, :spectrum.size(1)].transpose(0, 1)
            if self.complex_mask:
                factor = torch.complex(*factor.chunk(2, dim=0))
            cleaned[b, :own, 0] = torch.istft(spectrum * factor, window=window, length=own, **self.frames)
        return cleaned

class SISDRLoss(nn.Module):
    # SI-SDR (Le Roux et al. 2019) in dB with a minus sign, so lower is better: each clip over its own samples, then the
    # mean over the clips. A silent clean clip counts 0. It does not see how loud the prediction is.
    def __init__(self, zero_mean=False, eps=1e-8):
        super().__init__()
        self.zero_mean, self.eps = zero_mean, eps

    def forward(self, output, target, lengths=None):
        output, target = output.flatten(1), target.flatten(1).to(output.dtype)
        clips = []
        for b in range(output.size(0)):
            own = output.size(1) if lengths is None else int(lengths[b])
            sound, clean = output[b, :own], target[b, :own]
            if self.zero_mean:
                sound, clean = sound - sound.mean(), clean - clean.mean()
            power = (clean * clean).sum()
            if power <= self.eps:
                clips.append(0.0 * sound.sum())
                continue
            scaled = (sound * clean).sum() / (power + self.eps) * clean
            clips.append(-10.0 * torch.log10(((scaled ** 2).sum() + self.eps) / (((sound - scaled) ** 2).sum() + self.eps)))
        return torch.stack(clips).mean()

class MultiResolutionStftLoss(nn.Module):
    # Parallel WaveGAN's loss (Yamamoto et al. 2020): at each resolution |S - E| / |S| + mean |log S - log E|, S and E the
    # magnitudes of the clean sound and the prediction; the mean over the resolutions, then over the clips, each clip over
    # its own samples. A clip too short for a window counts 0 there; so does the first term of a silent clean clip.
    def __init__(self, sample_rate, resolutions_ms, convergence_weight=1.0, magnitude_weight=1.0, power_floor=1e-7):
        super().__init__()
        self.convergence_weight, self.magnitude_weight = convergence_weight, magnitude_weight
        self.power_floor = power_floor
        self.resolutions = []  # n_fft, window and hop in samples; n_fft the next power of two at or above the window
        for window_ms, hop_ms in resolutions_ms:
            window, hop = (math.floor(ms * sample_rate / 1000.0 + 0.5) for ms in (window_ms, hop_ms))
            self.resolutions.append((2 ** math.ceil(math.log2(window)), window, hop))

    def magnitudes(self, sound, n_fft, window, hop):
        spectrum = torch.stft(sound, n_fft, hop, window, torch.hann_window(window, dtype=sound.dtype, device=sound.device),
                              return_complex=True)
        return torch.sqrt(spectrum.real ** 2 + spectrum.imag ** 2 + self.power_floor)

    def forward(self, output, target, lengths=None):
        output, target = output.flatten(1), target.flatten(1).to(output.dtype)
        clips = []
        for b in range(output.size(0)):
            own = output.size(1) if lengths is None else int(lengths[b])
            total = 0.0 * output[b, :own].sum()
            for n_fft, window, hop in self.resolutions:
                if own <= n_fft // 2:
                    continue
                e = self.magnitudes(output[b, :own], n_fft, window, hop)
                s = self.magnitudes(target[b, :own], n_fft, window, hop)
                if (s ** 2).mean() > 2 * self.power_floor:
                    total = total + self.convergence_weight * torch.linalg.vector_norm(s - e) / torch.linalg.vector_norm(s)
                total = total + self.magnitude_weight * (s.log() - e.log()).abs().mean()
            clips.append(total / len(self.resolutions))
        return torch.stack(clips).mean()

class GeneratedModel(nn.Module):
    def __init__(self):
        super(GeneratedModel, self).__init__()
        self.layer0 = nn.GRU(input_size=17, hidden_size=4, num_layers=1, batch_first=True, bidirectional=False, dropout=0.0)
        self.layer1 = nn.LazyLinear(17)
        self.layer2 = ApplyMask(n_fft=32, win_length=32, hop_length=8, window='hann', center=True, pad_mode='reflect', complex_mask=False)

    def forward(self, audio, sound, audio_lengths=None, sound_lengths=None):
        # audio: the noisy sound as the layers read it (after a feature node: its features, scaled by Normalize when the graph has one); sound: the same noisy sound, [batch, samples, 1]
        # Each audio row's own steps: padded at the end to the batch's longest, and the batch carries each row's length (the Engine reads the same lengths); None: every step is real
        audio_lengths = torch.full((audio.size(0),), audio.size(1), dtype=torch.long) if audio_lengths is None else audio_lengths.cpu()
        # Each sound row's own steps: padded at the end to the batch's longest, and the batch carries each row's length (the Engine reads the same lengths); None: every step is real
        sound_lengths = torch.full((sound.size(0),), sound.size(1), dtype=torch.long) if sound_lengths is None else sound_lengths.cpu()
        x = audio
        x = nn.utils.rnn.pack_padded_sequence(x, audio_lengths, batch_first=True, enforce_sorted=False)
        x, h_n = self.layer0(x)
        x, _ = nn.utils.rnn.pad_packed_sequence(x, batch_first=True, total_length=audio.size(1))
        x = self.layer1(x)
        x = torch.sigmoid(x)
        v9 = x
        x = self.layer2(v9, sound, sound_lengths)  # the mask on the noisy sound's spectrum, back to sound
        return x, x  # one prediction per loss, in the losses' order

# Training setup
if __name__ == '__main__':
    # Create model
    model = GeneratedModel()
    print(model)

    # Losses (from the graph's loss nodes, in their order) and optimizer (from its optimizer node)
    criterion_head1 = SISDRLoss(zero_mean=False)
    criterion_head2 = MultiResolutionStftLoss(sample_rate=8000, resolutions_ms=[(10, 2), (25, 5), (50, 10)], convergence_weight=1, magnitude_weight=1)
    optimizer = optim.Adam(model.parameters(), lr=0.01, betas=(0.9, 0.999), eps=1e-8)

    # TODO: Add your training data here
    # Example training loop:
    # for epoch in range(num_epochs):
    #     for batch_idx, (audio, sound, audio_lengths, sound_lengths, clean, clean_lengths) in enumerate(train_loader):
    #         optimizer.zero_grad()
    #         head1_pred, head2_pred = model(audio, sound, audio_lengths, sound_lengths)
    #         loss = 1 * criterion_head1(head1_pred, clean, clean_lengths) + 0.5 * criterion_head2(head2_pred, clean, clean_lengths)
    #         loss.backward()
    #         optimizer.step()
