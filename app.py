from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator
import numpy as np
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import train_test_split

app=FastAPI(title='STRUCTURA-GIS AI research prototype')
class Config(BaseModel):
    shape: str='square'
    width: float=Field(12,ge=4,le=40)
    length: float=Field(12,ge=4,le=40)
    area: float=Field(144,ge=16,le=1600)
    stories: int=Field(3,ge=1,le=8)
    height: float=Field(3,ge=2.5,le=5.5)
    soil: str='loam'
    mode: str='horizontal'
    pga: float=Field(.3,ge=0,le=1.5)
    vertical: float=Field(.15,ge=0,le=1.5)
    wind: float=Field(120,ge=0,le=300)
    frequency: float=Field(1,ge=.3,le=4)
    duration: float=Field(5,ge=1,le=15)
    normalize: bool=True

    @model_validator(mode='after')
    def derive_target_area(self):
        self.area=self.width*self.length
        return self

class BestStructureRequest(BaseModel):
    location: str=Field('Talay',pattern='^(Talay|Cantil-e)$')
    width: float=Field(12,ge=4,le=40)
    length: float=Field(12,ge=4,le=40)
    area: float=Field(144,ge=16,le=1600)
    stories: int=Field(3,ge=1,le=8)
    height: float=Field(3,ge=2.5,le=5.5)
    soil: str='loam'
    mode: str='horizontal'
    pga: float=Field(.3,ge=0,le=1.5)
    vertical: float=Field(.15,ge=0,le=1.5)
    normalize: bool=True

    @model_validator(mode='after')
    def derive_target_area(self):
        self.area=self.width*self.length
        return self
SHAPES=['square','rectangle','L','T','U','circular']
def outline(c):
    p={'square':[[-1,-1],[1,-1],[1,1],[-1,1]],'rectangle':[[-1,-1],[1,-1],[1,1],[-1,1]],'L':[[-1,-1],[1,-1],[1,0],[0,0],[0,1],[-1,1]],'T':[[-1,-1],[1,-1],[1,-.3],[.35,-.3],[.35,1],[-.35,1],[-.35,-.3],[-1,-.3]],'U':[[-1,-1],[1,-1],[1,1],[.45,1],[.45,-.35],[-.45,-.35],[-.45,1],[-1,1]],'circular':[[np.cos(t),np.sin(t)] for t in np.linspace(0,2*np.pi,32,endpoint=False)]}[c.shape]
    w,l=c.width,c.length
    if c.shape in ('square','circular'): w=l=(w*l)**.5
    if c.shape=='rectangle' and abs(w-l)<1e-9: w*=2**.5; l/=2**.5
    p=np.array(p)*[w/2,l/2]; a=abs(np.sum(p[:,0]*np.roll(p[:,1],-1)-p[:,1]*np.roll(p[:,0],-1)))/2
    if c.normalize:p*=np.sqrt(c.area/a);a=c.area
    return p,a

def inside(x,y,p):
    hit=False
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        if (a[1]>y)!=(b[1]>y) and x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0]:hit=not hit
    return hit

def model(c):
    p,a=outline(c);lo=p.min(0);hi=p.max(0)
    # perimeter vertices plus interior columns at ~4 m spacing; circular perimeter sampled at 8 points
    boundary=p[::4] if c.shape=='circular' else p
    pts=list(boundary)
    for x in np.linspace(lo[0],hi[0],max(2,int(np.ceil((hi[0]-lo[0])/4))+1))[1:-1]:
      for y in np.linspace(lo[1],hi[1],max(2,int(np.ceil((hi[1]-lo[1])/4))+1))[1:-1]:
        if inside(x,y,p) and min(np.linalg.norm(np.array(pts)-[x,y],axis=1))>1:pts.append([x,y])
    return p,a,np.array(pts)

def simulate(c,frames=True):
    if c.shape not in SHAPES or c.mode not in ['horizontal','vertical','combined','wind'] or c.soil not in ['loam','clay','sand']:raise ValueError('Invalid configuration')
    p,a,pts=model(c); n=c.stories; h=c.height; m=a*400; E=200e9; side=.20; I=side**4/12; A=side**2; nc=len(pts)
    # floor-lumped shear-chain, identical prismatic steel columns in parallel; no torsion or gravity P-delta
    k=np.array([nc*12*E*I/h**3]*2+[nc*E*A/h]); fy=np.array([nc*2*250e6*(side**3/6)/h]*2+[nc*250e6*A]); alpha=.02
    B=np.eye(n)-np.eye(n,k=-1); mass=np.eye(n)*m
    dt=.02; total=c.duration+20; steps=int(total/dt); u=np.zeros((3,n));v=u.copy();acc=u.copy(); plastic=u.copy(); peak=np.zeros((3,n)); track=[]
    # Rayleigh mass-proportional damping, 5% at each axis fundamental frequency
    eig=np.linalg.eigvalsh(B.T@B)[0]; damp=.1*np.sqrt(k*eig/m)*m
    hard=alpha*k/(1-alpha); converged=True
    for i in range(1,steps+1):
      t=i*dt; env=np.sin(np.pi*t/c.duration)**2 if t<c.duration else 0.; wave=env*np.sin(2*np.pi*c.frequency*t)
      loads=np.zeros((3,n));
      if c.mode in ['horizontal','combined']:loads[0]=-m*9.80665*c.pga*wave
      if c.mode in ['vertical','combined']:loads[2]=-m*9.80665*c.vertical*wave
      if c.mode=='wind':loads[0]=.613*(c.wind/3.6)**2*np.ptp(p[:,1])*h*env
      for d in range(3):
        pred=u[d]+dt*v[d]+dt*dt*.25*acc[d]; vp=v[d]+dt*.5*acc[d]; q=pred.copy(); old=plastic[d].copy()
        for it in range(15):
          delta=B@q; trial=k[d]*(delta-old); xi=trial-hard[d]*old; dg=np.maximum(abs(xi)-fy[d],0)/(k[d]+hard[d]); pl=old+dg*np.sign(xi); f=k[d]*(delta-pl); tangent=np.where(dg>0,alpha*k[d],k[d]); aa=(q-pred)*4/dt**2; vv=vp+dt*.5*aa
          r=loads[d]-m*aa-damp[d]*vv-B.T@f
          if np.linalg.norm(r,np.inf)<max(.01,1e-8*fy[d]):break
          q+=np.linalg.solve(np.eye(n)*(4*m/dt**2+2*damp[d]/dt)+B.T@np.diag(tangent)@B,r)
        else:converged=False;break
        u[d]=q;v[d]=vv;acc[d]=aa;plastic[d]=pl;peak[d]=np.maximum(peak[d],abs(B@q)/h*100)
      if not converged:break
      if frames and (i%5==0 or i==steps):track.append([round(t,3),u.T.tolist()])
    force=np.array([B.T@(k[d]*(B@u[d]-plastic[d])) for d in range(3)])
    settled=bool(converged and np.max(abs(v))<.0001 and np.max(abs(force))<max(1.,m*9.80665*.001))
    residual=np.abs(B@u.T).T/h*100
    return dict(config=c.model_dump(),outline=p.tolist(),columns=pts.tolist(),area=a,dimensions=[float(x) for x in np.ptp(p,axis=0)],height=n*h,frames=track,peak_story=peak.T.tolist(),residual_story=residual.T.tolist() if settled else None,peak_drift=float(peak[:2].max()),residual_drift=float(residual[:2].max()) if settled else None,residual_vertical_mm=float(abs(u[2]).max()*1000) if settled else None,residual_displacement_mm=float(np.linalg.norm(u,axis=0).max()*1000) if settled else None,settled=settled,converged=converged,final_velocity=float(abs(v).max()),final_force=float(abs(force).max()),column_count=nc,initial_elastic_roof_stiffness_N_per_m=(k/n).tolist(),notes='Reduced-order floor-lumped bilinear shear/axial chain. No torsion, local member failure, soil interaction, gravity instability or calibrated deterioration. Soil and GIS are descriptive. Residual response is not remaining capacity.')
@app.post('/api/model')
def get_model(c:Config):
    if c.shape not in SHAPES:raise HTTPException(400,'Unknown geometry')
    p,a,pts=model(c);return dict(outline=p.tolist(),area=a,columns=pts.tolist(),config=c.model_dump(),dimensions=np.ptp(p,axis=0).tolist())
@app.post('/api/simulate')
def run(c:Config):
    try:return simulate(c)
    except ValueError as e:raise HTTPException(400,str(e))
@app.post('/api/compare')
def compare(c:Config):
    return [simulate(c.model_copy(update={'shape':s}),False) for s in SHAPES]
@app.post('/api/best-structure')
def best_structure(req:BestStructureRequest):
    model_dir=Path(__file__).parent/'ml/models'
    story_model_path=model_dir/'story_random_forest.joblib'
    report_path=model_dir/'training_report.json'
    if not story_model_path.exists():
        raise HTTPException(503,'CSV-derived story-response model has not been generated.')
    if not report_path.exists():
        raise HTTPException(503,'Offline model training report has not been generated.')
    if req.soil not in ['loam','clay','sand']:
        raise HTTPException(400,'Unknown soil classification')
    try:
        report=json.loads(report_path.read_text())
        selected_model=report.get('selected_model')
        if selected_model=='catboost':
            from catboost import CatBoostRegressor
            model_path=model_dir/'catboost.cbm'
            if not model_path.exists():
                raise HTTPException(503,'Selected CatBoost model has not been generated.')
            model=CatBoostRegressor()
            model.load_model(str(model_path))
        elif selected_model=='random_forest':
            model_path=model_dir/'random_forest.joblib'
            if not model_path.exists():
                raise HTTPException(503,'Selected Random Forest model has not been generated.')
            model=joblib.load(model_path)
        else:
            raise HTTPException(503,'Training report does not name a supported selected model.')
        story_model=joblib.load(story_model_path)
    except Exception as exc:
        if isinstance(exc,HTTPException):
            raise
        raise HTTPException(503,f'Offline model could not be loaded: {exc}')

    rankings={}
    for case in ('horizontal','vertical','combined'):
        scores={}
        for shape in ('square','rectangle','circular','L','T','U'):
            row=pd.DataFrame([{
                'location':req.location,
                'soil':req.soil,
                'length':req.length,
                'width':req.width,
                'stories':req.stories,
                'area':req.length*req.width,
                'story_height':req.height,
                'shape':shape,
                'load_case':case,
            }])
            scores[shape]=max(0.0,float(model.predict(row)[0]))
        minimum=min(scores.values())
        tied=[shape for shape,score in scores.items() if abs(score-minimum)<=0.0001]
        rankings[case]={
            'scores_pct':scores,
            'ranking':sorted(scores,key=scores.get),
            'preferred':tied,
        }
    story_predictions={}
    for case, ranking in rankings.items():
        best_shape=ranking['ranking'][0]
        story_predictions[case]={
            'shape':best_shape,
            'tied_shapes':ranking['preferred'],
            'stories':[],
        }
        for story_index in range(1,req.stories+1):
            story_row=pd.DataFrame([{
                'location':req.location,
                'soil':req.soil,
                'length':req.length,
                'width':req.width,
                'stories':req.stories,
                'area':req.length*req.width,
                'story_height':req.height,
                'shape':best_shape,
                'load_case':case,
                'story_index':story_index,
            }])
            predicted=story_model.predict(story_row)[0]
            story_predictions[case]['stories'].append({
                'story':story_index,
                'peak_horizontal_drift_pct':max(0.0,float(predicted[0])),
                'peak_vertical_deformation_pct':max(0.0,float(predicted[1])),
                'residual_horizontal_drift_pct':max(0.0,float(predicted[2])),
                'residual_vertical_deformation_pct':max(0.0,float(predicted[3])),
            })
        story_predictions[case]['most_affected_story']=max(
            story_predictions[case]['stories'],
            key=lambda row: max(row['peak_horizontal_drift_pct'],
                                row['peak_vertical_deformation_pct'])
        )['story']
    return {
        'prediction_only':True,
        'model':selected_model,
        'target':'Residual horizontal drift',
        'units':'percentage points',
        'direction':'lower is better',
        'tie_tolerance_percentage_points':0.0001,
        'comparison_constraint':{
            'location':req.location,
            'soil':req.soil,
            'length_m':req.length,
            'width_m':req.width,
            'stories':req.stories,
            'story_height_m':req.height,
            'area_m2':req.length*req.width,
            'equal_area_normalization':req.normalize,
            'horizontal_pga_g':0.3,
            'vertical_pga_g':0.15,
        },
        'rankings':rankings,
        'story_predictions':story_predictions,
        'model_validation':{
            'test_mae_percentage_points':report['test_selected']['mae'],
            'test_selection_accuracy':report['test_selected']['selection_accuracy'],
            'unique_winner_sets':report['test_selected']['unique_sets'],
            'unique_winner_accuracy':report['test_selected']['unique_accuracy'],
            'tie_caveat':f"Unique-winner test sets: {report['test_selected']['unique_sets']}.",
            'training_examples':report['training_examples'],
            'test_examples':report['test_examples'],
            'test_base_designs':report['test_bases'],
            'story_training_examples':report['story_training_examples'],
            'story_test_mae_percentage_points':report['story_test_mae_percentage_points'],
            'story_test_examples':report['story_test_examples'],
        },
        'caveat':'Independent-load-case prediction of the reduced-order simulator, not real-world safety or damage capacity. Story predictions are inferred from CSV-envelope simulations, with story-height scenarios from 2.5 to 5.5 m.',
    }
class Learn(BaseModel):
    rows:list[dict]
    target:Config
@app.post('/api/ai')
def learn(req:Learn):
    # independent scenarios supplied by user, no fabricated training observations
    def feature(c):return [SHAPES.index(c['shape']),c['width'],c['length'],c['area'],c['stories'],c['height'],['horizontal','vertical','combined','wind'].index(c['mode']),c['pga'],c['vertical'],c['wind'],c['frequency'],c['duration'],int(c['normalize'])]
    unique={tuple(feature(r['config'])):r for r in req.rows if r.get('settled') and r.get('residual_drift') is not None}
    if len(unique)<30:raise HTTPException(400,'At least 30 distinct settled simulation scenarios are required. Identical reruns do not count.')
    X=np.array(list(unique)); y=np.array([[r['peak_drift'],r['residual_drift'],r['residual_vertical_mm']] for r in unique.values()]); q=np.array(feature(req.target.model_dump()))
    if np.any(q<X.min(0)) or np.any(q>X.max(0)):raise HTTPException(400,'Target outside training feature ranges.')
    if not any(np.all(X[:,[0,6,12]]==q[[0,6,12]],axis=1)):raise HTTPException(400,'Target shape/scenario combination absent from training data.')
    xa,xb,ya,yb=train_test_split(X,y,test_size=.25,random_state=42); reg=ExtraTreesRegressor(n_estimators=100,random_state=42).fit(xa,ya); error=np.mean(abs(reg.predict(xb)-yb),axis=0); reg.fit(X,y)
    return dict(prediction=reg.predict([q])[0].tolist(),holdout_mae=error.tolist(),samples=len(X),target_seen=tuple(q) in unique,feature_importance=dict(zip(['geometry','width','length','area','stories','story_height','scenario','PGA','vertical_PGA','wind','frequency','duration','equal_area'],reg.feature_importances_.tolist())),note='Exploratory surrogate of reduced-order solver only; holdout error is not real-world validation. Not a safety or damage probability prediction.')
class Terrain(BaseModel):
    elevations: list[float]
    spacing_m: float=Field(ge=90,le=10000)

@app.post('/api/terrain')
def terrain(req:Terrain):
    z=np.asarray(req.elevations,dtype=float)
    if z.size!=49 or not np.isfinite(z).all():raise HTTPException(400,'Expected 49 finite elevation samples.')
    z=z.reshape(7,7); d=req.spacing_m
    south,east=np.gradient(z,d,d); north=-south
    slope=np.degrees(np.arctan(np.hypot(east,north)))
    gx,gy=east[3,3],north[3,3]
    aspect=float(np.degrees(np.arctan2(-gx,-gy))%360) if np.hypot(gx,gy)>1e-10 else None
    # Triangulated surface area of the sampled square, not the parcel or soil volume.
    a=0.
    for i in range(6):
      for j in range(6):
        p=np.array([0,0,z[i,j]]); q=np.array([d,0,z[i,j+1]]); r=np.array([0,d,z[i+1,j]]); t=np.array([d,d,z[i+1,j+1]])
        a+=(np.linalg.norm(np.cross(q-p,r-p))+np.linalg.norm(np.cross(t-q,r-q)))/2
    return dict(center=float(z[3,3]),min=float(z.min()),max=float(z.max()),mean=float(z.mean()),relief=float(np.ptp(z)),regionalSlope=float(slope[3,3]),mean_slope=float(slope.mean()),max_slope=float(slope.max()),grade_pct=float(np.hypot(gx,gy)*100),downslope_aspect=aspect,slope_grid=slope.tolist(),plan_area_m2=(6*d)**2,surface_area_m2=float(a),spacing_m=d)

@app.post('/api/ai/story')
def learn_story(req:Learn):
    c=req.target
    if c.shape not in SHAPES or c.mode not in ['horizontal','vertical','combined','wind']:raise HTTPException(400,'Unknown configuration')
    active={'horizontal':['pga','frequency','duration'],'vertical':['vertical','frequency','duration'],'combined':['pga','vertical','frequency','duration'],'wind':['wind','duration']}[c.mode]
    keys=['width','length','area','height','normalize']+active
    def features(cfg):return [float(cfg[k]) for k in keys]
    # A separate model per geometry, story count and hazard; no ordinal shape coding.
    unique={}
    for row in req.rows:
      cfg=row.get('config',{})
      if not row.get('settled') or cfg.get('shape')!=c.shape or cfg.get('mode')!=c.mode or cfg.get('stories')!=c.stories:continue
      try:
        x=tuple(features(cfg)); peak=np.asarray(row['peak_story'],float); residual=np.asarray(row['residual_story'],float)
        if peak.shape!=(c.stories,3) or residual.shape!=peak.shape or not np.isfinite(peak).all() or not np.isfinite(residual).all():continue
        y=np.column_stack((np.hypot(peak[:,0],peak[:,1]),peak[:,2],np.hypot(residual[:,0],residual[:,1]),residual[:,2]))
        if np.isfinite(x).all():unique[x]=y
      except (KeyError,ValueError,TypeError):continue
    if len(unique)<20:raise HTTPException(400,'Need at least 20 distinct settled scenarios for this geometry, story count and hazard. Generate targeted training scenarios.')
    X=np.asarray(list(unique)); Y=np.asarray(list(unique.values())).reshape(len(X),-1); q=np.asarray(features(c.model_dump()))
    if np.any(q<X.min(0)-1e-9) or np.any(q>X.max(0)+1e-9):raise HTTPException(400,'Target outside training ranges. Generate targeted scenarios.')
    xa,xb,ya,yb=train_test_split(X,Y,test_size=.25,random_state=42)
    reg=ExtraTreesRegressor(n_estimators=100,random_state=42).fit(xa,ya)
    err=np.mean(abs(reg.predict(xb)-yb),axis=0).reshape(c.stories,4)
    reg.fit(X,Y); pred=reg.predict([q])[0].reshape(c.stories,4)
    # inactive axes are zero by construction of this uncoupled solver
    return dict(config=c.model_dump(),samples=len(X),holdout_samples=len(xb),target_seen=tuple(q) in unique,prediction=pred.tolist(),holdout_mae=err.tolist(),columns=['peak horizontal drift %','peak vertical axial deformation ratio %','residual horizontal drift %','residual vertical axial deformation ratio %'],note='Story-level surrogate of synthetic solver outcomes, not member damage probability. Random scenario holdout; no real-world validation.')

app.mount('/',StaticFiles(directory=Path(__file__).parent/'static',html=True),name='static')
