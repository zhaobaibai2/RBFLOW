"""Pinned upstream numerical kernels with explicit straight-road object facades."""
import ast, math
from functools import lru_cache
from types import SimpleNamespace as NS
from dataclasses import dataclass
import numpy as np
from shapely.geometry import Polygon, Point, LineString
from .common import ROOT, read

@lru_cache(None)
def selected(path,names):
    tree=ast.parse((ROOT/'upstream'/path).read_text())
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    if len(nodes)!=len(names): raise ValueError('Missing upstream numerical definition')
    return ast.Module(body=nodes,type_ignores=[])

def compile_selected(path,names,namespace):
    exec(compile(ast.fix_missing_locations(selected(path,tuple(names))),str(ROOT/'upstream'/path),'exec'),namespace)
    return namespace

@lru_cache(None)
def otp():
    ns=dict(np=np,ndarray=np.ndarray,dataclass=dataclass,Tuple=tuple,math=math,
        **{k:getattr(math,k) for k in ('cos','sin','sqrt','asin','acos','tan','exp','log2')})
    compile_selected('code_otp/utils/simple_agent.py',('Agent','get_rotated_bbox','get_approximated_bbox','calc_agent_risk'),ns)
    compile_selected('code_otp/utils/ellipse.py',('Ellipse2D',),ns)
    ns['plan_pace']=.1
    compile_selected('code_otp/planner.py',('moment_s','agt_radius_xy','agt_risk_radius','agt_nominal_xy'),ns)
    return ns

@dataclass
class Road:
    origin: np.ndarray
    basis: np.ndarray
    theta: float
    centers: np.ndarray
    width: float
    lower: float
    upper: float
    def point(self,p): return self.basis@(np.asarray(p)-self.origin)
    def world(self,p): return self.origin+self.basis.T@np.asarray(p)

def road_from_geometry(geometry):
    lanes=geometry['lanes'][:2]
    a=np.asarray(lanes[0]['center'],float); vec=a[-1]-a[0]; vec/=np.linalg.norm(vec)
    basis=np.asarray([vec,[-vec[1],vec[0]]]); origin=a[0]
    centers=np.sort([float((basis@(np.asarray(l['center'][0])-origin))[1]) for l in lanes])
    width=float(lanes[0]['width'])
    return Road(origin,basis,math.atan2(vec[1],vec[0]),centers,width,centers.min()-width/2,centers.max()+width/2)

def agent(body,road):
    xy=road.point(body['position']); vel=road.basis@np.asarray(body['velocity'])
    return otp()['Agent'](id=body.get('actor_id','ego'),x=float(xy[0]),y=float(xy[1]),h=float(body['heading']-road.theta),
        v=float(np.linalg.norm(vel)),length=float(body['length']),width=float(body['width']))

def bbox(a): return np.asarray(otp()['get_rotated_bbox'](a),float).reshape(4,2)

def boundary_score(ego,road):
    y=bbox(ego)[:,1]; clearance=min(float(y.min()-road.lower),float(road.upper-y.max()))
    return float(np.clip(1.-clearance,0.,1.)),clearance

class Dynamic:
    def __init__(self,a):
        self.a=a
        self.state=NS(position=np.array([a.x,a.y]),velocity=a.v)
        self.poly=Polygon(bbox(a))
    def occupancy_at_time(self,t): return NS(shape=NS(shapely_object=self.poly))
    def state_at_time(self,t): return self.state
class Static(Dynamic): pass

class StraightNetwork:
    def __init__(self,road):
        self.road=road; self.lanes=[]
        for i,c in enumerate(road.centers):
            self.lanes.append(NS(lanelet_id=i,left_vertices=np.array([[-100.,c+road.width/2],[400.,c+road.width/2]]),
                right_vertices=np.array([[-100.,c-road.width/2],[400.,c-road.width/2]]),
                adj_left_same_direction=i<len(road.centers)-1,adj_right_same_direction=i>0,adj_left=i+1,adj_right=i-1))
    def find_lanelet_by_position(self,positions): return [[int(np.argmin(abs(self.road.centers-p[1])))] for p in positions]
    def find_lanelet_by_id(self,i): return self.lanes[i]
class IdentityCLCS:
    def convert_to_curvilinear_coords(self,x,y): return np.array([x,y])
    def convert_list_of_polygons_to_curvilinear_coords_and_rasterize(self,polygons,*args): return [[[p]] for p in polygons]

@lru_cache(None)
def pf_class():
    module=selected('commonroad-crime/commonroad_crime/measure/potential/pf.py',('PF',))
    ns=dict(np=np,Polygon=Polygon,Point=Point,LineString=LineString,CriMeBase=object,
        TypePotential=NS(PF='PF'),TypeMonotone=NS(POS='POS'),CriMeConfiguration=object,State=object,
        StaticObstacle=Static,DynamicObstacle=Dynamic,logger=None,
        utils_log=NS(print_and_log_warning=lambda *args:None,print_and_log_info=lambda *args:None),
        utils_gen=NS(int_round=lambda x,n:round(float(x),n)))
    def closest(state,pts): return np.asarray(LineString(pts).interpolate(LineString(pts).project(Point(state.position))).coords[0])
    ns['utils_sol']=NS(compute_lanelet_width_orientation=lambda lane,pos: (float(lane.left_vertices[0,1]-lane.right_vertices[0,1]),0.),
        compute_closest_coordinate_from_list_of_points=closest,
        compute_veh_dis_to_boundary=lambda state,network: (state.position[1]-network.road.lower,network.road.upper-state.position[1]))
    exec(compile(ast.fix_missing_locations(module),'pinned-CriMe-PF','exec'),ns)
    return ns['PF']

def pf_components(ego,others,road,point=None):
    cfg=read(ROOT/'configs/evaluator_contract.json')['pf']
    pf=object.__new__(pf_class()); pf.configuration=NS(potential=NS(**cfg)); pf.time_step=0
    pf.ego_vehicle=Dynamic(ego); pf.sce=NS(obstacles=[pf.ego_vehicle]+[Dynamic(a) for a in others],lanelet_network=StraightNetwork(road))
    pf.clcs=IdentityCLCS(); pf._d_ego=ego.y; pf._s_ego=ego.x
    s,d=(ego.x,ego.y) if point is None else point
    state=pf.ego_vehicle.state
    with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
        components=dict(lane=float(pf._calc_lane_potential(state,d)),road=float(pf._calc_road_potential(state,d)),
            car=float(pf._calc_car_potential(state,s,d,False)),velocity=float(pf._calc_velocity_potential(state,s)))
        total=float(pf.calc_total_potential(state,s,d,False))
    # Singular raw components preserved in arrays; total is capped exactly as upstream.
    return components,total

def moment_s(k,e1,e2,dt):
    if k==0:return 0.,0.
    return .5*dt**2*k**2*e1, k*(2*k-1)*(2*k+1)*dt**4/12*e2+k*(k-1)*(3*k*k-k-1)*dt**4/12*e1**2

def risk_radius(a,k,dt,sx,sy,risk=.5,matrix='quadratic'):
    rx,ry=otp()['agt_radius_xy'](a)
    rot=np.array([[math.cos(a.h),-math.sin(a.h)],[math.sin(a.h),math.cos(a.h)]])
    mat=rot if matrix=='original' else rot@np.diag([1/rx**2,1/ry**2])@rot.T
    vx=moment_s(k,0.,sx*sx,dt)[1]; vy=moment_s(k,0.,sy*sy,dt)[1]
    variance=float(mat[0,0]*vx+mat[1,1]*vy)
    if variance<0: raise ValueError('Original OTP rotation-matrix moment is negative')
    return 1+math.sqrt(2/risk*variance)

def rac_shapes(ego,others,steps=(10,20,40)):
    c=read(ROOT/'configs/evaluator_contract.json')['rac']; dt=c['dt']; scale=math.sqrt(c['original_dt']/dt)
    shapes=[]
    for a in others:
        for k in steps:
            r=risk_radius(a,k,dt,c['sigma_ax_reference']*scale,c['sigma_ay_reference']*scale,c['risk_level'])
            rx,ry=otp()['agt_radius_xy'](a)
            shapes.append(dict(actor_id=a.id,step=int(k),time=k*dt,x=a.x+a.v*math.cos(a.h)*k*dt,
                y=a.y+a.v*math.sin(a.h)*k*dt,rx=rx*r,ry=ry*r,heading=a.h))
    return shapes

def rac_score(ego,others,road):
    # Point-to-inflated-ellipse margin, using ego half dimensions (explicit derivative).
    margins=[]
    for sh in rac_shapes(ego,others,range(41)):
        t=sh['time']; ex=ego.x+ego.v*math.cos(ego.h)*t; ey=ego.y+ego.v*math.sin(ego.h)*t
        dx,dy=ex-sh['x'],ey-sh['y']; co,si=math.cos(sh['heading']),math.sin(sh['heading'])
        margins.append(math.sqrt(((co*dx+si*dy)/(sh['rx']+ego.length/2))**2+((-si*dx+co*dy)/(sh['ry']+ego.width/2))**2)-1)
    margin=min(margins) if margins else 1e6
    collision=1.-margin
    boundary=boundary_score(ego,road)[0]
    return collision,max(collision,boundary),margin

def score(frame,geometry):
    road=road_from_geometry(geometry); ego=agent(frame['ego'],road)
    others=[agent(b,road) for b in frame['obstacles']]
    ttc=max([otp()['calc_agent_risk'](ego,a) for a in others],default=0.)
    parts,pf=pf_components(ego,others,road)
    rac,rac_union,margin=rac_score(ego,others,road); boundary,clearance=boundary_score(ego,road)
    return dict(ttc=ttc,ttc_boundary=max(ttc,boundary),pf=pf,pf_lane=parts['lane'],pf_road=parts['road'],
        pf_car=parts['car'],pf_velocity=parts['velocity'],rac=rac,rac_boundary=rac_union,rac_margin=margin,
        boundary=boundary,clearance_m=clearance)
