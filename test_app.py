import pytest
import numpy as np
from fastapi.testclient import TestClient
from app import app,Config,SHAPES,model,simulate,Learn,learn
@pytest.mark.parametrize('shape',SHAPES)
def test_area(shape):
    p,a,col=model(Config(shape=shape));assert a==144;assert len(col)>=4;assert np.isfinite(col).all()
@pytest.mark.parametrize('mode',['horizontal','vertical','combined','wind'])
def test_modes(mode):
    r=simulate(Config(mode=mode));assert r['converged'];assert r['settled'];assert r['frames'];assert r['residual_drift']>=0
    if mode=='vertical':assert r['peak_drift']==0
    if mode in ['horizontal','wind']:assert r['residual_vertical_mm']==0

def test_zero():
    r=simulate(Config(mode='combined',pga=0,vertical=0));assert r['settled'];assert r['peak_drift']==0;assert r['residual_displacement_mm']==0

def test_independent():
    c=Config(pga=.9);r=simulate(c,False);simulate(Config(pga=1.5),False);s=simulate(c,False);assert r==s

def test_plastic_response():
    r=simulate(Config(shape='square',stories=8,area=600,pga=1.5,frequency=.6,duration=10),False);assert r['converged'];assert r['peak_drift']>0

def test_api():
    c=TestClient(app);assert c.get('/').status_code==200;assert c.post('/api/model',json={'stories':0}).status_code==422;assert c.post('/api/simulate',json={'mode':'invalid'}).status_code==400

def test_ai():
    base=Config();rows=[simulate(base.model_copy(update={'shape':SHAPES[i%6],'mode':['horizontal','vertical','combined','wind'][(i//6)%4],'pga':.12+.025*i,'vertical':.05+.012*i,'wind':80+4*i}),False) for i in range(36)]
    assert sum(r['settled'] for r in rows)>=30
    pred=learn(Learn(rows=rows,target=base));assert len(pred['prediction'])==3;assert pred['samples']>=30


def test_rectangle_distinct():
    p,a,_=model(Config(shape="rectangle")); assert np.isclose(np.ptp(p[:,0])/np.ptp(p[:,1]),2)

def test_terrain_plane():
    from app import terrain,Terrain
    z=[100+10*x for y in range(7) for x in range(7)]
    r=terrain(Terrain(elevations=z,spacing_m=100));assert np.isclose(r['grade_pct'],10);assert np.isclose(r['regionalSlope'],np.degrees(np.arctan(.1)));assert r['downslope_aspect']==270;assert np.isclose(r['surface_area_m2'],360000*np.sqrt(1.01))
def test_terrain_flat():
    from app import terrain,Terrain
    r=terrain(Terrain(elevations=[50]*49,spacing_m=100));assert r['downslope_aspect'] is None;assert r['max_slope']==0;assert r['surface_area_m2']==r['plan_area_m2']
def test_terrain_invalid():
    c=TestClient(app);assert c.post('/api/terrain',json={'elevations':[1,2], 'spacing_m':100}).status_code==400

def test_story_ai():
    from app import learn_story
    base=Config(stories=2,mode='vertical');rows=[simulate(base.model_copy(update={'vertical':.05+i*.01}),False) for i in range(24)]
    p=learn_story(Learn(rows=rows,target=base));assert np.asarray(p['prediction']).shape==(2,4);assert np.asarray(p['holdout_mae']).shape==(2,4);assert np.all(np.asarray(p['prediction'])[:,[0,2]]==0);assert p['samples']==24
