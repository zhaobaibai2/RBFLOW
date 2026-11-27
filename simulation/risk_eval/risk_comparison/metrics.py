"""Episode/physical-scene clustered metrics; undefined quantities are explicit."""
import numpy as np
from sklearn.metrics import average_precision_score,roc_auc_score,precision_recall_curve

def threshold(y,score):
    y=np.asarray(y);score=np.asarray(score);neg=np.sort(score[y==0])
    if not len(neg):return None
    # Strict > and conservative order statistic keep DEV empirical FPR <= .05, ties included.
    return float(neg[max(0,int(np.ceil(.95*len(neg)))-1)])

def measures(y,score,cut=None,probability=False):
    y=np.asarray(y,int);score=np.asarray(score,float)
    if not len(y):return dict(n=0,positive=0,prevalence=None,auprc=None,auroc=None,recall_at_dev_fpr05=None,brier=None)
    if not np.isfinite(score).all():raise ValueError('Nonfinite risk score')
    pos=int(y.sum());neg=len(y)-pos
    return dict(n=len(y),positive=pos,prevalence=float(y.mean()),
        auprc=float(average_precision_score(y,score)) if pos else None,
        auroc=float(roc_auc_score(y,score)) if pos and neg else None,
        recall_at_dev_fpr05=float(np.mean(score[y==1]>cut)) if pos and cut is not None else None,
        test_fpr=float(np.mean(score[y==0]>cut)) if neg and cut is not None else None,
        brier=float(np.mean((score-y)**2)) if probability else None)

def clustered_ci(y,score,clusters,probability=False,cut=None,repeats=400):
    # Cluster across all seed replicates of one physical scene, retaining their pairing.
    y=np.asarray(y,int);score=np.asarray(score,float)
    clusters=np.asarray(clusters);names,cluster_ids=np.unique(clusters,return_inverse=True)
    if len(names)<2:return {}
    # Sort once. Integer cluster multiplicities equal literal bootstrap duplication,
    # including tied-score precision and ROC groups, without repeated large sorts.
    order=np.argsort(-score,kind='stable');sorted_score=score[order];ys=y[order]
    starts=np.r_[0,np.flatnonzero(np.diff(sorted_score)!=0)+1]
    rng=np.random.default_rng(873091);vals={}
    for _ in range(repeats):
        multiplicity=np.bincount(rng.integers(0,len(names),len(names)),minlength=len(names))
        weights=multiplicity[cluster_ids];w=weights[order]
        pos=np.add.reduceat(w*ys,starts);neg=np.add.reduceat(w*(1-ys),starts)
        cp=np.cumsum(pos);cn=np.cumsum(neg);p=cp[-1];n=cn[-1];metrics={}
        if p:
            precision=np.divide(cp,cp+cn,out=np.zeros_like(cp,dtype=float),where=cp+cn>0)
            metrics['auprc']=float(np.sum(pos*precision)/p)
            if cut is not None:metrics['recall_at_dev_fpr05']=float(np.sum(weights*y*(score>cut))/p)
        if p and n:metrics['auroc']=float(np.sum(pos*(n-cn+.5*neg))/(p*n))
        if probability:metrics['brier']=float(np.sum(weights*(score-y)**2)/weights.sum())
        for k,v in metrics.items():vals.setdefault(k,[]).append(v)
    return {k:dict(lower=float(np.quantile(v,.025)),upper=float(np.quantile(v,.975)),valid_replicates=len(v),
        cluster_unit='physical scene; all three training seeds retained') for k,v in vals.items()}
