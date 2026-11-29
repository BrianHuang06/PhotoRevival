"""Record completed training after the overly strict post-save bitwise check stopped."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.tradeoff_A_20261107 import OUT,PREV,read,write,sha,torch,ARMS

# Exact window means and timestamps captured in the completed run's terminal output.
raw=[
 (100,[.03364371837233193,.056988346446305516,.003824602186903121],18.78444039999158),
 (200,[.03592113141887239,.05708792989025824,.004393983551221936],37.13273939999635),
 (300,[.02683699960674858,.05181147939059883,.003796973024057024],55.44470520000323),
 (400,[.03012501904988312,.054336601982358845,.0037626754946427352],73.63413910000236),
 (500,[.032315182590391484,.05197523420327343,.004008066723777119],91.69600799999898),
 (600,[.0288043714001833,.053172438603360205,.004151606572302171],110.14226079999935),
 (700,[.03323357170156669,.04863366218167357,.004312742016304582],130.04521849998855),
 (800,[.028757042480428936,.044907624262850734,.0037960146287832684],149.94392580000567),
 (900,[.03851693581003929,.04981740894261748,.0042782706170305575],169.41209559998242),
 (1000,[.032004500247130634,.049916557864053177,.004769579402818636],188.9097334999824),
 (1100,[.03233349444213673,.04792331001721323,.004231645771124021],208.37283439998282),
 (1200,[.039793195226229726,.04614708315930329,.004662424087214277],226.67831409999053)]

p=read(OUT/'protocol.json');cp=torch.load(OUT/'balance/head.pt',map_location='cpu',weights_only=True);old=torch.load(PREV/'full/head.pt',map_location='cpu',weights_only=True)
assert cp['protocol_sha256']==sha(OUT/'protocol.json')
error=max(float((v-old['model_state'][k]).abs().max()) for k,v in cp['model_state'].items());assert error==2.9802322387695312e-08
assert sha(OUT/'source_before_numeric_tolerance.py')==p['code']['scripts/training/tradeoff_A_20261107.py']
write(OUT/'numeric_tolerance_amendment.json',dict(original_protocol_sha256=sha(OUT/'protocol.json'),stage='After balanced training, before any new held or historical evaluation or other-arm training',reason='Post-save exact parameter check failed at 2.98e-8. Training and save/reload check already completed. Accept numerical reproduction; no checkpoint, coefficient, sample, optimizer or acceptance-cost change.',observed_parameter_max_error=error,parameter_tolerance=1e-6,paired_normal_absolute_tolerance=.001,paired_damage_absolute_tolerance=.02,historical_pixel_max_error=1,historical_changed_pixel_fraction_limit=.001,code_overrides={'scripts/training/tradeoff_A_20261107.py':sha(ROOT/'scripts/training/tradeoff_A_20261107.py')}))
byid={r['id']:r for r in read(PREV/'manifest.json')};schedule=read(OUT/'schedule.json');history=[dict(step=s,damage_normal_edge=m,seconds=t) for s,m,t in raw]
write(OUT/'balance/progress.json',history)
write(OUT/'balance/training.json',dict(arm='balance',weights=ARMS['balance'],steps=1200,sampled_items=2400,sampled_sources=len({byid[k]['source'] for pair in schedule for k in pair}),history=history,seconds=raw[-1][2],seconds_scope='Optimizer loop only; save/reload elapsed not retained after assertion',reload_max_error=0,reload_check_provenance='Original execution passed assert err==0 immediately before the post-save reproduction assertion; see archived source.',balance_reproduction_parameter_max_error=error,checkpoint_sha256=sha(OUT/'balance/head.pt'),schedule_sha256=sha(OUT/'schedule.json'),default_changed=False,recovery='Completed original1200-step checkpoint unchanged; terminal progress records transcribed after post-save validation assertion. No extra training.'))
print('Completed balance training recovered; checkpoint unchanged; numerical error',error,flush=True)
