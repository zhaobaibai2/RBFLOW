"""Data-bound IEEE double-column panels, informed by pinned OTP plot scripts."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as PatchPolygon,Ellipse
from mpl_toolkits.axes_grid1.inset_locator import inset_axes,mark_inset
from sklearn.metrics import precision_recall_curve
from .common import ROOT,read,write,sha
from .evaluators import road_from_geometry,agent,bbox,pf_components,rac_shapes
COLORS={'ttc':'#4477AA','ttc_boundary':'#4477AA','pf':'#228833','rac':'#CCBB44','rac_boundary':'#CCBB44','hazard_union':'#AA3377'}


def style():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':8,'axes.titlesize':9,
        'legend.fontsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'mathtext.fontset':'cm','pdf.fonttype':42,'svg.fonttype':'none'})

def save(fig,path,provenance):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    for ext in ('pdf','svg','png'):fig.savefig(path.with_suffix('.'+ext),dpi=600,bbox_inches='tight')
    write(path.with_suffix('.json'),dict(provenance,plotter_sha256=sha(__file__)));plt.close(fig)

def case(root):
    # Preregistered geometry rule: first ordered cut-in with a visible neighbour within 25m after 1s.
    root=Path(root)
    for seed in (9109,9203,9301):
        result=read(root/str(seed)/'result.json')
        rows=[r for r in result['rows'] if r['scene']['family']=='cut_in']
        for r in sorted(rows,key=lambda r:r['source_scenario_id']):
            p=root/str(seed)/f"episodes/{r['index']:04d}"
            g=read(p/'geometry_samples.json');arrays=dict(np.load(p/'inputs.npz',allow_pickle=False))
            for i,frame in enumerate(g['frames']):
                if frame['time']<1 or not frame['obstacles']:continue
                if min(np.linalg.norm(np.asarray(b['position'])-frame['ego']['position']) for b in frame['obstacles'])<=25:
                    return seed,p,r,g,i,arrays
    raise ValueError('Preregistered R1 geometry case not available; do not choose by Hazard win')

def r1(track,root):
    style();seed,p,receipt,g,i,data=case(root)
    from .model import FrozenModel
    model=FrozenModel(seed,'cuda');frame=g['frames'][i];geometry=g['geometry'];road=road_from_geometry(geometry)
    ego=agent(frame['ego'],road);others=[agent(b,road) for b in frame['obstacles']]
    xs=np.linspace(ego.x-12,ego.x+38,60);ys=np.linspace(road.lower-.3,road.upper+.3,32)
    X,Y=np.meshgrid(xs,ys);U=np.empty_like(X)
    for idx in np.ndindex(X.shape):U[idx]=pf_components(ego,others,road,(X[idx],Y[idx]))[1]
    candidates=model.candidates(data['x'][i]);cdf=model.curves(np.broadcast_to(data['x'][i],(64,312)),candidates)
    steer=np.linspace(-1,1,41);long=np.linspace(-1,1,41);S,L=np.meshgrid(steer,long);grid=np.c_[S.ravel(),L.ravel()]
    heat=model.curves(np.broadcast_to(data['x'][i],(len(grid),312)),grid)[:,-1].reshape(S.shape)
    # Candidate longitudinal quantiles fixed before looking at risk outputs.
    order=np.argsort(candidates[:,1],kind='stable');chosen=order[[6,31,57]]
    fig,axs=plt.subplots(2,2,figsize=(7.16,4.7),layout='constrained',gridspec_kw={'height_ratios':[.6,1]})
    def traffic(ax):
        for c in road.centers:ax.axhline(c-road.width/2,color='0.45',lw=.6,ls='--')
        ax.axhline(road.upper,color='0.25',lw=.9);ax.axhline(road.lower,color='0.25',lw=.9)
        for a,c in [(ego,'#4477AA')]+[(b,'#999999') for b in others]:ax.add_patch(PatchPolygon(bbox(a),facecolor=c,edgecolor='black',lw=.5,zorder=5))
        ax.set(xlim=(xs.min(),xs.max()),ylim=(ys.min(),ys.max()),xlabel='Road longitude (m)',ylabel='Road lateral position (m)')
        ax.set_aspect('equal',adjustable='box')
    ax=axs[0,0];im=ax.contourf(X,Y,U,levels=20,cmap='viridis');traffic(ax);ax.set_title('(a) CriMe-PF spatial potential')
    cax=inset_axes(ax,width='3%',height='100%',loc='center left',bbox_to_anchor=(1.035,0,1,1),bbox_transform=ax.transAxes,borderpad=0)
    fig.colorbar(im,cax=cax,ticks=np.linspace(float(U.min()),float(U.max()),3),label='PF score')
    inset=inset_axes(ax,width='38%',height='45%',loc='upper left',borderpad=1)
    inset.contourf(X,Y,U,levels=im.levels,cmap='viridis')
    for a,c in [(ego,'#4477AA')]+[(b,'#999999') for b in others]:inset.add_patch(PatchPolygon(bbox(a),facecolor=c,edgecolor='black',lw=.4))
    near=others[0];inset.set_xlim(near.x-5,near.x+5);inset.set_ylim(near.y-2,near.y+2);inset.set_xticks([]);inset.set_yticks([])
    mark_inset(ax,inset,loc1=2,loc2=4,fc='none',ec='0.5',lw=.5)
    ax=axs[0,1];traffic(ax);ax.set_title('(b) OTP-derived risk corridor (geometry)',pad=22,fontsize=8)
    shades={10:'#4477AA',20:'#EE7733',40:'#CC3311'}
    for sh in rac_shapes(ego,others):
        ax.add_patch(Ellipse((sh['x'],sh['y']),2*sh['rx'],2*sh['ry'],angle=np.rad2deg(sh['heading']),
            facecolor=shades[sh['step']],alpha=.12,edgecolor=shades[sh['step']],lw=.8))
    for a in others:
        times=np.linspace(0,2,41);ax.plot(a.x+a.v*np.cos(a.h)*times,a.y+a.v*np.sin(a.h)*times,'k--',lw=.7)
    for k,c in shades.items():ax.plot([],[],color=c,label=f'{k*.05:g} s')
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.04),ncol=3,fontsize=6,borderaxespad=0)
    ax=axs[1,0];im=ax.pcolormesh(S,L,heat,vmin=0,vmax=max(float(heat.max()),1e-8),cmap='magma',shading='auto')
    ax.scatter(candidates[:,0],candidates[:,1],s=9,c='cyan',edgecolor='black',lw=.25,label='64 Raw Flow candidates')
    ax.set(xlabel='Steering action',ylabel='Longitudinal action',xlim=(-1,1),ylim=(-1,1),title='(c) Hazard action-conditional risk')
    ax.legend(loc='lower left',fontsize=6);ax.text(.02,.98,'Outside candidate support: model extrapolation',va='top',transform=ax.transAxes,color='white',fontsize=6)
    fig.colorbar(im,ax=ax,label='First union event probability at 2 s')
    ax=axs[1,1]
    for j,c in zip(chosen,['#4477AA','#228833','#AA3377']):ax.plot(np.arange(1,41)*.05,cdf[j],color=c,label=f'Long. action {candidates[j,1]:+.2f}')
    ax.set(xlim=(0,2),ylim=(0,1),xlabel='Future time (s)',ylabel='First-event cumulative probability',title='(d) Hazard first-event CDF')
    ax.legend();ax.grid(alpha=.2)
    # Retain the mandatory 0..1 primary CDF axis and show tiny genuine probabilities
    # in a labelled inset; do not manufacture a more dangerous representative scene.
    if float(cdf[chosen].max())<.05:
        detail=inset_axes(ax,width='50%',height='38%',loc='center',borderpad=1)
        for j,c in zip(chosen,['#4477AA','#228833','#AA3377']):detail.plot(np.arange(1,41)*.05,cdf[j],color=c,lw=.8)
        detail.set_xlim(0,2);detail.set_ylim(0,max(float(cdf[chosen].max())*1.1,1e-8));detail.tick_params(labelsize=5)
        detail.ticklabel_format(axis='y',style='sci',scilimits=(0,0));detail.yaxis.get_offset_text().set_fontsize(5)
        detail.set_title('Probability zoom',fontsize=6);detail.grid(alpha=.15)
    np.savez_compressed(ROOT/f'figures/{track}_R1_arrays.npz',X=X,Y=Y,pf=U,steering=S,longitudinal=L,hazard_grid=heat,candidates=candidates,cdf=cdf,chosen=chosen)
    model.verify()
    save(fig,ROOT/f'figures/{track}_R1',dict(seed=seed,episode=str(p),input_sha256=sha(p/'inputs.npz'),sample_step=int(data['steps'][i]),
        scenario_id=receipt['scenario_id'],selection='first sorted cut_in, time>=1s, visible neighbour distance<=25m',
        candidate_selection='longitudinal quantiles 10/50/90%; no outcome selection',source='OTP-derived layouts; true saved MetaDrive geometry',
        semantics='predicted CDF only; no E3 counterfactual validation'))

def r2(track):
    style();fig,axs=plt.subplots(2,2,figsize=(7.16,5.3),layout='constrained');loaded={}
    for role,ax,title in [('TEST_ID',axs[0,0],'(a) ID precision–recall'),('TEST_OOD',axs[0,1],'(b) OOD precision–recall')]:
        p=ROOT/f'results/{track}/{role.lower()}/risk_arrays.npz';a=dict(np.load(p,allow_pickle=False));loaded[role]=a
        valid=a['union_known'][:,2];y=a['union_y'][valid,2]
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision',title=title)
        if not y.sum():ax.text(.5,.5,'Not estimable: no positive events',ha='center',transform=ax.transAxes);continue
        for name in ('ttc_boundary','pf','rac_boundary','hazard_union'):
            scores=a['hazard'][valid,39] if name=='hazard_union' else a[name][valid]
            precision,recall,_=precision_recall_curve(y,scores);ax.plot(recall,precision,label='TTC/THW + boundary' if name=='ttc_boundary' else name.replace('_',' '),color=COLORS[name])
        ax.axhline(y.mean(),ls=':',c='0.5',label=f'Prevalence {y.mean():.3f}')
        ax.set(xlim=(0,1),ylim=(0,1),xlabel='Recall',ylabel='Precision',title=title);ax.legend()
    ax=axs[1,0]
    for role,c in [('TEST_ID','#4477AA'),('TEST_OOD','#AA3377')]:
        a=loaded[role];valid=a['union_known'][:,2];y=a['union_y'][valid,2];pred=a['hazard'][valid,39]
        edges=np.linspace(0,1,11);means=[];freq=[];counts=[]
        for lo,hi in zip(edges[:-1],edges[1:]):
            keep=(pred>=lo)&(pred<hi if hi<1 else pred<=hi)
            if keep.any():means.append(pred[keep].mean());freq.append(y[keep].mean());counts.append(int(keep.sum()))
        ax.plot(means,freq,'o-',color=c,label=role+(' (no events)' if not y.sum() else ''))
    ax.plot([0,1],[0,1],'k:',lw=.8);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed union event frequency',title='(c) Hazard reliability');ax.legend()
    ax=axs[1,1]
    for role,c in [('TEST_ID','#4477AA'),('TEST_OOD','#AA3377')]:
        a=loaded[role];b=[]
        for j,h in enumerate((10,20,40)):
            valid=a['union_known'][:,j];b.append(float(np.mean((a['hazard'][valid,h-1]-a['union_y'][valid,j])**2)))
        ax.plot([.5,1,2],b,'o-',c=c,label=role+(' (no events)' if not a['union_y'][:,2].sum() else ''))
    ax.set(xlabel='Prediction horizon (s)',ylabel='Brier score',title='(d) Hazard time-dependent error');ax.legend();ax.grid(alpha=.2)
    save(fig,ROOT/f'figures/{track}_R2',dict(event='collision OR offroad',track=track,
        sources={r:sha(ROOT/f'results/{track}/{r.lower()}/risk_arrays.npz') for r in loaded},calibration_bins='fixed 0.1-width bins'))

def control():
    style()
    for track in ('source_aligned','native_pid'):
        p=ROOT/f'results/acceptance/physical_{track}.json';a=read(p);fig,axs=plt.subplots(2,2,figsize=(7.16,4.5),layout='constrained')
        for ax,family in zip(axs.ravel(),('normal','follow_brake','cut_in','yield_recover')):
            rows=a['traces'][family]
            if rows:
                t=[r['time'] for r in rows];ax.plot(t,[r['target_speed'] for r in rows],'--',label='Target speed');ax.plot(t,[r['actual_speed'] for r in rows],label='Actual speed')
                if family=='cut_in':
                    second=ax.twinx();second.plot(t,[r['position'][1] for r in rows],c='0.5',lw=.8,label='World lateral position');second.set_ylabel('Position (m)')
                ax.legend()
            else:ax.text(.5,.5,'No NPC',ha='center',transform=ax.transAxes)
            ax.set(title=family,xlabel='Time (s)',ylabel='Speed (m/s)')
        save(fig,ROOT/f'figures/{track}_NPC_acceptance',dict(source=str(p),sha256=sha(p),fixture=a.get('npc_only_fixture')))

def supplement(track,root):
    style();seed,p,receipt,g,_,_=case(root);a=dict(np.load(p/'risk_arrays.npz',allow_pickle=False))
    with np.load(p/'inputs.npz',allow_pickle=False) as inputs:a['action']=inputs['action']
    t=a['steps']*.05;fig,axs=plt.subplots(2,2,figsize=(7.16,4.8),layout='constrained')
    speed=[np.linalg.norm(f['ego']['velocity']) for f in g['frames']]
    axs[0,0].plot(t,speed,label='Ego');other=[np.linalg.norm(f['obstacles'][0]['velocity']) if f['obstacles'] else np.nan for f in g['frames']]
    axs[0,0].plot(t,other,label='Visible lead');axs[0,0].set(title='(a) Actual speed',ylabel='Speed (m/s)');axs[0,0].legend()
    axs[0,1].plot(t,a['action'][:,0],label='Steering');axs[0,1].plot(t,a['action'][:,1],label='Longitudinal')
    axs[0,1].set(title='(b) Executed Raw Flow requests',ylabel='Native action',ylim=(-1.05,1.05));axs[0,1].legend()
    ax=axs[1,0];ax.plot(t,a['ttc'],color=COLORS['ttc'],label='TTC/THW');ax.set(title='(c) Native criticality scores',ylabel='TTC/THW score',ylim=(0,1));ax.legend(loc='upper left')
    second=ax.twinx();second.plot(t,a['pf'],color=COLORS['pf'],label='PF');second.set_ylabel('PF potential');second.legend(loc='upper right')
    ax=axs[1,1];ax.plot(t,a['hazard'][:,39],color=COLORS['hazard_union'],label='Hazard 2 s');ax.set(title='(d) Probability and geometry',ylabel='Union event probability',ylim=(0,1));ax.legend(loc='upper left')
    second=ax.twinx();second.plot(t,a['rac_margin'],color='#BB7711',label='RAC margin');second.set_ylabel('Normalized geometric margin');second.legend(loc='upper right')
    for ax in axs.ravel():ax.set_xlabel('Executed time (s)');ax.grid(alpha=.15)
    provenance=dict(episode=str(p),scenario_id=receipt['scenario_id'],sha256=sha(p/'risk_arrays.npz'),sample_stride_s=.5,
        semantics='Requests are recorded native step inputs, not independent actuator measurements; lead only while visible')
    save(fig,ROOT/f'figures/{track}_risk_timeseries',provenance)
    path=ROOT/f'results/{track}/test_id/risk_arrays.npz';data=dict(np.load(path,allow_pickle=False));valid=data['union_known'][:,2];y=data['union_y'][valid,2]
    fig,axs=plt.subplots(2,2,figsize=(7.16,4.5),layout='constrained')
    for ax,name,label in zip(axs.ravel(),('ttc_boundary','pf','rac_boundary','hazard_union'),('TTC/THW + boundary score','PF potential','RAC-derived + boundary score','Hazard union probability')):
        values=data['hazard'][valid,39] if name=='hazard_union' else data[name][valid]
        edges=np.linspace(values.min()-.0001,values.max()+.0001,31)
        for cls,color in ((0,'#4477AA'),(1,'#CC3311')):
            if (y==cls).any():ax.hist(values[y==cls],bins=edges,density=True,histtype='step',lw=1,label=f'Event={cls}, n={(y==cls).sum()}',color=color)
        ax.set(xlabel=label,ylabel='Density');ax.legend(fontsize=6)
    save(fig,ROOT/f'figures/{track}_risk_distributions',dict(source=str(path),sha256=sha(path),event='union within 2 s',
        semantics='Continuous windows remain correlated; native score scales are separate'))
