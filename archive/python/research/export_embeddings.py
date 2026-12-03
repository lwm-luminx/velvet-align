"""One-time research export only. The resulting ONNX graphs are consumed by Rust."""
import sys, json, hashlib, argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import onnxruntime as ort

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('kind', choices=['beats', 'musicfm'])
parser.add_argument('--sources', type=Path, required=True, help='contains beats/ and musicfm/ upstream checkouts and conformer-config.json')
parser.add_argument('--models', type=Path, required=True, help='contains the pinned source checkpoints and msd_stats.json')
args = parser.parse_args()
ROOT = args.sources.resolve()
MODELS = args.models.resolve()
torch.set_num_threads(4)

def export(kind):
    if kind == 'beats':
        sys.path.insert(0, str(ROOT/'beats'))
        from BEATs import BEATs, BEATsConfig
        checkpoint = torch.load(MODELS/'beats.pt', map_location='cpu', weights_only=True)
        model = BEATs(BEATsConfig(checkpoint['cfg'])).eval()
        model.load_state_dict(checkpoint['model'])
        class Encoder(torch.nn.Module):
            def __init__(self, model): super().__init__(); self.model=model
            def forward(self, fbank):
                m=self.model
                features=m.patch_embedding(fbank.unsqueeze(1)).flatten(2).transpose(1,2)
                features=m.layer_norm(features)
                if m.post_extract_proj is not None: features=m.post_extract_proj(features)
                features=m.encoder(m.dropout_input(features), padding_mask=None)[0]
                return features
        encoder=Encoder(model).eval()
        rate=16000
        wave=torch.sin(torch.arange(rate*10, dtype=torch.float32)*2*torch.pi*220/rate)[None]*0.2
        inputs=model.preprocess(wave)
    else:
        sys.path.insert(0, str(ROOT))
        from transformers.models.wav2vec2_conformer.configuration_wav2vec2_conformer import Wav2Vec2ConformerConfig
        Wav2Vec2ConformerConfig.from_pretrained = classmethod(lambda cls, *_a, **_k: cls.from_json_file(str(ROOT/'conformer-config.json')))
        from musicfm.model.musicfm_25hz import MusicFM25Hz
        model=MusicFM25Hz(stat_path=str(MODELS/'msd_stats.json'), model_path=None).eval()
        checkpoint=torch.load(MODELS/'musicfm.pt', map_location='cpu', weights_only=True)
        model.load_state_dict({k[6:]:v for k,v in checkpoint['state_dict'].items()}, strict=True)
        # Preserve the checkpoint's rounded buffers; regenerated float32 filters differ.
        frontend = model.preprocessor_melspec_2048.mel_stft
        filters = frontend.mel_scale.fb.detach().cpu()
        coefficients = {
            'window': frontend.spectrogram.window.detach().cpu().tolist(),
            'filters': [[[i, float(filters[i, band])] for i in range(filters.shape[0])
                         if filters[i, band] != 0] for band in range(filters.shape[1])],
        }
        (MODELS/'musicfm_frontend.json').write_text(json.dumps(coefficients, separators=(',', ':'))+'\n')
        class Encoder(torch.nn.Module):
            def __init__(self, model): super().__init__(); self.conv=model.conv; self.conformer=model.conformer
            def forward(self, mel):
                return self.conformer(self.conv(mel), output_hidden_states=True)['hidden_states'][7]
        encoder=Encoder(model).eval()
        rate=24000
        wave=torch.sin(torch.arange(rate*10, dtype=torch.float32)*2*torch.pi*220/rate)[None]*0.2
        inputs=model.normalize(model.preprocessing(wave, ['melspec_2048']))['melspec_2048']
    target=MODELS/f'{kind}.onnx'
    print(kind, 'input', inputs.shape, flush=True)
    with torch.no_grad():
        reference=encoder(inputs).numpy()
        torch.onnx.export(encoder, (inputs,), str(target), input_names=['features'], output_names=['embeddings'],
                          opset_version=17, dynamo=False)
    opts=ort.SessionOptions(); opts.intra_op_num_threads=4
    session=ort.InferenceSession(str(target), sess_options=opts, providers=['CPUExecutionProvider'])
    result=session.run(None, {'features':inputs.numpy()})[0]
    a=reference.mean(axis=1).flatten(); b=result.mean(axis=1).flatten()
    cosine=float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    difference=float(np.max(np.abs(reference-result)))
    assert cosine>0.9999, cosine
    wave.numpy().astype('<f4').tofile(MODELS/f'{kind}-reference-wave.f32')
    inputs.numpy().astype('<f4').tofile(MODELS/f'{kind}-reference-input.f32')
    reference.astype('<f4').tofile(MODELS/f'{kind}-reference-output.f32')
    report={'model':kind, 'inputShape':list(inputs.shape), 'outputShape':list(result.shape), 'cosine':cosine,
            'maxAbsError':difference, 'sha256':hashlib.file_digest(open(target,'rb'),'sha256').hexdigest(),
            'bytes':target.stat().st_size, 'torch':torch.__version__, 'onnxruntime':ort.__version__}
    (MODELS/f'{kind}-export.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report), flush=True)

export(args.kind)
