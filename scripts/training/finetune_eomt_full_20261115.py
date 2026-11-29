"""Full-parameter EoMT, same frozen2500 schedule/recipe, final endpoint only."""
import sys,time,hashlib,copy
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training import finetune_eomt_20261115 as base
from torch.utils.checkpoint import checkpoint
torch=base.torch
OUT=base.BASE/'eomt_full_finetune_20261115'
WEIGHTS=Path('D:/PhotoRevivalData/experiments/eomt_full_finetune_20261115')
def trainable(model):
    model.requires_grad_(True)
    return [n for n,_ in model.named_parameters()]
def recomputation(model):
    for layer in model.layers:
        original=layer.forward
        def forward(*args,_original=original,**kwargs):
            return checkpoint(_original,*args,use_reentrant=False,**kwargs)
        layer.forward=forward
def digest(v):return hashlib.sha256(v.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def prepare():
    OUT.mkdir(parents=True,exist_ok=True);WEIGHTS.mkdir(parents=True,exist_ok=True)
    p=copy.deepcopy(base.read(base.OUT/'protocol.json'))
    assert base.sha(ROOT/'scripts/training/finetune_eomt_20261115.py')==p['train_script_sha256']
    assert base.sha(p['schedule_path'])==p['schedule_sha256']
    for path,h in p['assets'].items():assert base.sha(path)==h
    for name,h in p['source']['sha256'].items():assert base.sha(Path(p['source']['path'])/name)==h
    smoke=base.BASE/'eomt_full_feasibility_20261115/result.json';assert base.read(smoke)['passed']
    p.update(authorization='User authorizes full-parameter EoMT2500 updates, other recipe conditions unchanged, all250/6line comparison against partial4block EoMT and current detector.',
        parent_training_protocol=str(base.OUT/'protocol.json'),parent_training_protocol_sha256=base.sha(base.OUT/'protocol.json'),
        shared_train_script_sha256=p['train_script_sha256'],train_script_sha256=base.sha(__file__),
        evaluation_entry_sha256=base.sha(ROOT/'scripts/evaluation/evaluate_eomt_full_20261115.py'),
        trainable='All314811410 parameters (433 tensors), all24blocks plus embeddings and output modules; no frozen student parameters',
        mode='Same eval-mode attention/dropout behavior with gradients enabled on all parameters',
        memory_changes='Non-reentrant checkpointing all24blocks; AdamW foreach=False. Same BF16/FP32, batch1,512 tensors. Memory implementation changes recorded, not bitwise identical kernel claim.',
        lr_group_policy='Unchanged: parameter names layers.* use3e-6, all others3e-5; newly unfrozen embeddings fall into original non-layer group.',
        feasibility_result=str(smoke),feasibility_sha256=base.sha(smoke),
        formal_restart='Fresh original weights/teacher/AdamW/seed; previous3step feasibility updates excluded',
        comparators='Frozen previous partial4block EoMT and mixed-window SegFormer; both EoMT same argmax/fixed0.5 and independently10source calibrated to same current-FPR budget',
        visual_selection='All8real+6fixedmaterial+6line plus max full-calibrated TP gain and FP increase per tone versus current and partial; deduplicate',
        partial_completion_sha256=base.sha(base.OUT/'completion.json'),partial_records_sha256=base.sha(base.OUT/'records.json'))
    if (OUT/'protocol.json').exists():assert base.read(OUT/'protocol.json')==p
    else:base.write(OUT/'protocol.json',p)
    return p
def main():
    p=prepare();assert not (WEIGHTS/'endpoint.pt').exists()
    base.setup();torch.manual_seed(p['seed']);torch.cuda.manual_seed_all(p['seed'])
    model=base.load_model(p['source']['path']);names=trainable(model);recomputation(model)
    teacher=base.load_model(p['source']['path']);opt=base.optimizer(model)
    for group in opt.param_groups:group['foreach']=False
    before={n:digest(v) for n,v in model.named_parameters()}
    schedule=base.read(p['schedule_path']);assert len(schedule)==2500
    torch.cuda.reset_peak_memory_stats();logs=[];start=time.monotonic()
    for i,item in enumerate(schedule):
        row=base.step(model,teacher,opt,item,min((i+1)/50,1.));logs.append(dict(step=i+1,kind=item['kind'],**row))
        if i==0:
            assert all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters())
            assert digest(model.embeddings.patch_embeddings.weight)!=before['embeddings.patch_embeddings.weight']
            base.write(OUT/'implementation_check.json',dict(passed=True,first_update_changes_embedding=True,all433tensors_have_finite_gradients=True,full_trainable_parameters=sum(v.numel() for v in model.parameters())))
        if (i+1)%25==0:
            progress=dict(step=i+1,total=2500,seconds=time.monotonic()-start,loss=row['loss'],peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
            base.write(OUT/'progress.json',progress);base.write(OUT/'training_logs.json',logs);print(base.json.dumps(progress),flush=True)
    assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in model.parameters())
    assert all(v.dtype==torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v))
    unchanged=[n for n,v in model.named_parameters() if digest(v)==before[n]];assert not unchanged
    torch.save(dict(state_dict={n:v.detach().cpu() for n,v in model.named_parameters()},protocol_sha256=base.sha(OUT/'protocol.json'),updates=2500,trainable_names=names),WEIGHTS/'endpoint.pt')
    base.write(OUT/'training_complete.json',dict(updates=2500,endpoint=str(WEIGHTS/'endpoint.pt'),endpoint_sha256=base.sha(WEIGHTS/'endpoint.pt'),seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,trainable_parameters=sum(v.numel() for v in model.parameters()),changed_tensors=len(names),unchanged_tensors=unchanged,fp32_master_optimizer=True,final_loss=logs[-1]['loss']))
    print('TRAINING_COMPLETE',flush=True)
if __name__=='__main__':main()
