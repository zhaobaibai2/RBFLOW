"""Native top-down GIF/PNG and actual world-coordinate trajectory views.

These functions only visualize provided recorded trajectories. They never run a
policy, invent a trajectory, or select the best episode.
"""
from pathlib import Path
import html
import json
import numpy as np
from PIL import Image,ImageDraw
from .storage import write_json


def _image(array):
    a=np.asarray(array)
    if a.ndim!=3 or a.shape[-1] not in (3,4): raise ValueError('Native renderer did not return RGB/RGBA')
    if a.dtype!=np.uint8:
        if not np.isfinite(a).all(): raise ValueError('Nonfinite renderer output')
        a=np.clip(a*(255 if a.max()<=1 else 1),0,255).astype(np.uint8)
    return Image.fromarray(a).convert('RGB')


def polygon(frame):
    length,width=frame['length'],frame['width'];theta=frame['heading']
    corners=np.array([[length/2,width/2],[length/2,-width/2],[-length/2,-width/2],[-length/2,width/2],[length/2,width/2]])
    rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
    return corners@rot.T+np.asarray(frame['position'])


def save_visuals(trace,native_frames,out,title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    if not native_frames: raise ValueError('No native frames; refusing to fabricate an image')
    times=trace['native_frame_times'];images=[]
    for a,t in zip(native_frames,times):
        im=_image(a);draw=ImageDraw.Draw(im)
        draw.text((8,8),f'{title} | t={t:.2f}s | actual Raw policy',stroke_width=1)
        images.append(im)
    durations=[max(1,int(round(1000*(b-a)))) for a,b in zip(times[:-1],times[1:])]+[500]
    images[-1].save(out/'topdown.png')
    images[0].save(out/'topdown.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
    fig,ax=plt.subplots(figsize=(13,4))
    for lane in trace['geometry']['lanes']:
        center=np.asarray(lane['center']); tangent=np.gradient(center,axis=0)
        tangent/=np.maximum(np.linalg.norm(tangent,axis=1,keepdims=True),1e-10)
        normal=np.stack([-tangent[:,1],tangent[:,0]],axis=1)
        for sign in (-1,1):
            edge=center+sign*lane['width']/2*normal
            ax.plot(edge[:,0],edge[:,1],linewidth=.8)
    frames=trace['frames'];pos=np.asarray([f['ego']['position'] for f in frames])
    ax.plot(pos[:,0],pos[:,1],linewidth=2,label='Executed Raw trajectory')
    for i in np.unique(np.linspace(0,len(frames)-1,min(6,len(frames))).astype(int)):
        p=polygon(frames[i]['ego']);ax.plot(p[:,0],p[:,1],linewidth=.9)
        ax.annotate(f"{frames[i]['time']:.1f}s",pos[i],fontsize=8)
    n=len(frames[0]['obstacles'])
    for j in range(n):
        xy=np.asarray([f['obstacles'][j]['position'] for f in frames])
        ax.plot(xy[:,0],xy[:,1],linestyle='--',label=f'Obstacle {j+1}')
        for index in (0,len(frames)-1):
            p=polygon(frames[index]['obstacles'][j]);ax.plot(p[:,0],p[:,1],linewidth=.8)
    goal=trace['geometry']['goal'];ax.scatter([goal[0]],[goal[1]],marker='*',s=130,label='Goal reference')
    last=frames[-1]
    status='COLLISION' if last['collision'] else 'OFFROAD' if last['offroad'] else 'ARRIVED' if last['success'] else 'TIMEOUT'
    ax.set_title(title+' | '+status+' | world-coordinate replay, not Flow latent paths')
    ax.set_xlabel('World x (m)');ax.set_ylabel('World y (m)');ax.set_aspect('equal',adjustable='datalim');ax.legend(loc='best',fontsize=8)
    fig.tight_layout();fig.savefig(out/'trajectory.png',dpi=160);plt.close(fig)
    write_json(out/'visualization.json',dict(actor_hash=trace['actor_hash'],scene=trace['scene'],
                status=status,native_frames=len(images),frame_times=times,last_frame_hold_ms=500,
                source='actual MetaDrive renderer and recorded world poses',selected_by='fixed episode index, not outcome'))


def index_html(out,rows,title):
    out=Path(out)
    blocks=[]
    for row in rows:
        visual=row.get('visual')
        line=f"<h3>{html.escape(row['family'])} / scene {row['scene_seed']}</h3><p>Safe arrival: {row['safe_success']}; collision: {row['collision']}; route: {row['route_completion']:.3f}</p>"
        if visual:
            rel=html.escape(visual,quote=True)
            line+=f'<img loading="lazy" width="900" src="{rel}/topdown.gif"><br><img loading="lazy" width="900" src="{rel}/trajectory.png">'
        blocks.append(line)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(title)+'</title><h1>'+html.escape(title)+'</h1><p>Fixed evaluation-prefix visualizations. All episodes, including failures, remain in results.json.</p>'+''.join(blocks),encoding='utf-8')
