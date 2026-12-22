"""Offline functional checks, including a replay from raw frames rather than cached graph pairs."""
import sys,torch
from score_frames import score
from graphmeta.encoders.multimodal import MultimodalNodeEncoder,NodeEncoderConfig
from graphmeta.models.local_ssde import LocalSSDE,comparison
from graphmeta.models.ssde import SSDE
from train_eval import _collate
from fit_views import packed,example
import fit_views
from prepare_views import D,S,O,get,sha
def main():
    fit_views.init()
    fold=fit_views.design
    rows=[r for r in fold['samples'] if fold['splits']['primary'][r['task']]=='test']
    enc=MultimodalNodeEncoder(NodeEncoderConfig(mode='pretrained',cache_dir=str(S/'work/cache'),local_files_only=True,fallback=False))
    torch.manual_seed(42)
    for timing in ['before','after']:
        ref,fol,_=_collate([example(r,timing,'local') for r in rows])
        args=(packed(ref),packed(fol))
        model=LocalSSDE(input_dim=ref.x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1).eval()
        plain=SSDE(input_dim=ref.x.size(1),hidden_dim=256,gnn_layers=3,dropout=.1).eval()
        plain.load_state_dict({k:v for k,v in model.state_dict().items() if not k.startswith('detail_')})
        with torch.no_grad():
            assert torch.equal(model(*args).score,plain(*args).score)
            z=comparison(ref.spatial_detail,ref.spatial_detail)
            assert not z.count_nonzero()
            model.load_state_dict(torch.load(S/'work/weights'/('local_'+timing+'.pt'),weights_only=True))
            output=model(*args)
            actual=output.score
            base=SSDE.forward(model,*args)
            assert torch.equal(output.pair_scalars,base.pair_features[:,-8:])
            assert torch.equal(output.local_features,output.pair_features[:,-8:])
            assert not torch.equal(output.local_features,output.pair_scalars)
            heat=model.temporal_heatmap(*args)
            assert len(heat)==len(rows)
            for i,h in enumerate(heat):
                assert h["pair_features"]==base.pair_features[i,-8:].tolist()
                assert h["local_features"]==output.local_features[i].tolist()
                assert h["score"]==actual[i].item()
            assert all(not h["local_features"] for h in plain.temporal_heatmap(*args))
            swapped=(*args[1][:10],args[0][10])
            assert (model(args[0],swapped).score-actual).abs().max()>1e-5
            model.use_visual=False
            blind=(*args[1][:7],torch.zeros_like(args[1][7]),*args[1][8:10])
            assert torch.equal(model(*args).score,model(args[0],blind).score)
            assert all(not h["local_features"] for h in model.temporal_heatmap(*args))
            model.use_visual=True
            try:model(args[0],blind)
            except ValueError:pass
            else:raise AssertionError('Missing descriptor accepted')
        tests=get(O/'runs'/('primary_'+timing+'_local_42.json'))['test']
        for r,y in zip(rows,tests):
            assert r['id']==y['id']
            folder=D/'study'/r['task'].split('-')[-1]
            result=score(folder/'base',folder/r['id'].split('-')[-1],timing,enc)
            assert abs(result['score']-y['score'])<1e-6 and result['alarm']==y['pred']
        print('PASS',timing,len(rows),'raw input scores, zero start, local contribution, visual switch, missing descriptor rejection')
if __name__=='__main__':main()
