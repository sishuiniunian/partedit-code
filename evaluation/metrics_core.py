"""Explicit metric primitives; no model inference or source modification."""
import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.color import rgb2lab,deltaE_ciede2000
from skimage.metrics import structural_similarity

def lab(rgb):
    return rgb2lab(rgb.astype(np.float32)/255.,illuminant='D65',observer='2')

def delta(a,b):
    """CIEDE2000 kL=kC=kH=1, with stable exact-180-degree hue branches.

    The installed skimage version fails Sharma pair10 at the discontinuity.
    Use float64 and a 1e-12-degree tie tolerance; verify all 34 published pairs.
    """
    x=np.asarray(a,dtype=np.float64);y=np.asarray(b,dtype=np.float64)
    L1,a1,b1=np.moveaxis(x,-1,0);L2,a2,b2=np.moveaxis(y,-1,0)
    C1=np.hypot(a1,b1);C2=np.hypot(a2,b2);cb=(C1+C2)/2
    G=.5*(1-np.sqrt(cb**7/(cb**7+25.**7)))
    A1=(1+G)*a1;A2=(1+G)*a2;P1=np.hypot(A1,b1);P2=np.hypot(A2,b2)
    H1=np.degrees(np.arctan2(b1,A1))%360;H2=np.degrees(np.arctan2(b2,A2))%360
    zero=P1*P2==0;dh=H2-H1;tol=1e-12
    dh=np.where(dh>180+tol,dh-360,dh);dh=np.where(dh< -180-tol,dh+360,dh);dh=np.where(zero,0,dh)
    dH=2*np.sqrt(P1*P2)*np.sin(np.radians(dh/2));dC=P2-P1;dL=L2-L1
    Hb=(H1+H2)/2
    Hb=np.where(np.abs(H1-H2)>180+tol,np.where(H1+H2<360,Hb+180,Hb-180),Hb)
    Hb=np.where(zero,H1+H2,Hb);Cb=(P1+P2)/2;Lb=(L1+L2)/2
    T=1-.17*np.cos(np.radians(Hb-30))+.24*np.cos(np.radians(2*Hb))+.32*np.cos(np.radians(3*Hb+6))-.20*np.cos(np.radians(4*Hb-63))
    Sl=1+.015*(Lb-50)**2/np.sqrt(20+(Lb-50)**2);Sc=1+.045*Cb;Sh=1+.015*Cb*T
    angle=30*np.exp(-((Hb-275)/25)**2);Rc=2*np.sqrt(Cb**7/(Cb**7+25.**7));Rt=-Rc*np.sin(np.radians(2*angle))
    l=dL/Sl;c=dC/Sc;h=dH/Sh
    return np.sqrt(np.maximum(0,l*l+c*c+h*h+Rt*c*h))

def region_mean(values,mask):
    return float(np.mean(values[mask])) if np.any(mask) else None

def scope_scores(changed,gt):
    tp=int(np.count_nonzero(changed&gt)); fp=int(np.count_nonzero(changed&~gt)); fn=int(np.count_nonzero(~changed&gt))
    gt_area=tp+fn
    return dict(iou=tp/(tp+fp+fn) if tp+fp+fn else 1.,precision=tp/(tp+fp) if tp+fp else 0.,
        recall=tp/gt_area if gt_area else 0.,COR=fp/gt_area if gt_area else 0.,tp=tp,fp=fp,fn=fn)


def _get_bin_seeds(X,bin_size,min_bin_freq=1):
    bins={}
    for pt in X:
        b=tuple(np.round(pt/bin_size))
        bins[b]=bins.get(b,0)+1
    seeds=np.array([pt for pt,freq in bins.items() if freq>=min_bin_freq],dtype=np.float32)
    if len(seeds)==len(X) or len(seeds)==0:
        return X
    return seeds.astype(np.float64)*bin_size


def _meanshift_fit_predict(X,bandwidth=0.05,max_iter=300):
    seeds=_get_bin_seeds(X,bandwidth,1)
    tree=cKDTree(X)
    stop_thresh=1e-3*bandwidth
    center_intensity={}
    for seed in seeds:
        my_mean=seed.astype(np.float64)
        it=0
        while True:
            idx=tree.query_ball_point(my_mean,bandwidth)
            if not idx:
                n_pts=0
                break
            n_pts=len(idx)
            old_mean=my_mean
            my_mean=X[idx].mean(axis=0)
            if np.linalg.norm(my_mean-old_mean)<=stop_thresh or it==max_iter:
                break
            it+=1
        if n_pts>0:
            center_intensity[tuple(my_mean)]=n_pts
    if not center_intensity:
        return X[:1],np.zeros(len(X),dtype=int)
    sorted_items=sorted(center_intensity.items(),key=lambda t:(t[1],t[0]),reverse=True)
    sorted_centers=np.array([t[0] for t in sorted_items],dtype=np.float64)
    unique=np.ones(len(sorted_centers),dtype=bool)
    ctree=cKDTree(sorted_centers)
    for i,c in enumerate(sorted_centers):
        if unique[i]:
            unique[ctree.query_ball_point(c,bandwidth)]=False
            unique[i]=True
    centers=sorted_centers[unique]
    _,labels=cKDTree(centers).query(X,k=1)
    return centers,labels


def cluster_part_color(
    rgb,
    measurement,
    *,
    erosion_kernel_size=5,
    erosion_iterations=1,
    min_core_pixels=200,
    max_samples=3000,
    random_seed=42,
    bandwidth=0.05,
    lightness_weight=0.2,
    lightness_quantiles=(0.65,0.85),
    min_lit_pixels=10,
    max_iter=300,
):
    """CIELAB anisotropic MeanShift (mode='ours') with relaxed evaluation fallback.

    Preserves 5x5 erosion -> random sampling (seed=42) -> L*0.2 weighting ->
    MeanShift(bandwidth=0.05) -> dominant-cluster 65%~85% L* quantile sRGB median.
    Falls back to un-eroded mask if eroded core < min_core_pixels so small parts still score.
    """
    assert measurement.any()
    mask=measurement!=0
    if erosion_iterations>0:
        core=ndimage.binary_erosion(
            mask,
            structure=np.ones((erosion_kernel_size,erosion_kernel_size),dtype=bool),
            iterations=erosion_iterations,
            border_value=0,
        )
        valid=rgb[core]
        if len(valid)<min_core_pixels:
            valid=rgb[mask]
    else:
        valid=rgb[mask]

    if len(valid)>max_samples:
        idx=np.random.default_rng(random_seed).choice(len(valid),max_samples,replace=False)
        sampled=valid[idx]
    else:
        sampled=valid

    lab_vals=rgb2lab(sampled.astype(np.float64)/255.,illuminant='D65',observer='2')
    feat=np.empty_like(lab_vals)
    feat[:,0]=(lab_vals[:,0]/100.)*lightness_weight
    feat[:,1:]=(lab_vals[:,1:]+128.)/255.

    _,labels=_meanshift_fit_predict(feat,bandwidth=bandwidth,max_iter=max_iter)
    uniq,cnts=np.unique(labels,return_counts=True)
    order=np.argsort(-cnts,kind='stable')
    dom=uniq[order[0]]
    dom_ratio=float(cnts[order[0]]/len(labels))
    sel=labels==dom
    dom_rgb,dom_L=sampled[sel],lab_vals[sel,0]
    lo,hi=np.quantile(dom_L,lightness_quantiles)
    lit=dom_rgb[(dom_L>=lo)&(dom_L<=hi)]
    final=np.median(lit if len(lit)>=min_lit_pixels else dom_rgb,axis=0)
    rgb_tuple=tuple(int(v) for v in np.clip(np.floor(final+.5),0,255))
    return rgb_tuple,dom_ratio,len(uniq)


def cluster_pair_de(rgb_a,rgb_b,measurement):
    rep_a,_,_=cluster_part_color(rgb_a,measurement)
    rep_b,_,_=cluster_part_color(rgb_b,measurement)
    a=lab(np.asarray(rep_a,dtype=np.uint8).reshape(1,1,3))
    b=lab(np.asarray(rep_b,dtype=np.uint8).reshape(1,1,3))
    return float(delta(a,b)[0,0]),list(rep_a),list(rep_b)


def representative_de(rgb,measurement,target_rgb):
    assert measurement.any()
    rep_rgb,_,_=cluster_part_color(rgb,measurement)
    a=lab(np.asarray(rep_rgb,dtype=np.uint8).reshape(1,1,3))
    b=lab(np.asarray(target_rgb,dtype=np.uint8).reshape(1,1,3))
    return float(delta(a,b)[0,0]),list(rep_rgb)

def local_ssim(output_lab,expected_lab,gt):
    valid=ndimage.binary_erosion(gt,structure=np.ones((11,11),dtype=bool),border_value=0)
    if not valid.any(): return None,0
    _,score=structural_similarity(output_lab[:,:,0],expected_lab[:,:,0],data_range=100.,win_size=11,
        gaussian_weights=True,sigma=1.5,use_sample_covariance=False,full=True)
    return float(np.mean(score[valid])),int(valid.sum())

def tests():
    # Sharma et al. reference pairs: standard case, low-chroma zero, and
    # known hue-angle discontinuities. Remaining full data validated below.
    pairs=[([50,2.6772,-79.7751],[50,0,-82.7485],2.0425),
        ([50,3.1571,-77.2803],[50,0,-82.7485],2.8615),
        ([50,2.8361,-74.0200],[50,0,-82.7485],3.4412),
        ([50,-1.3802,-84.2814],[50,0,-82.7485],1.),
        ([50,-1.1848,-84.8006],[50,0,-82.7485],1.),
        ([50,-.9009,-85.5211],[50,0,-82.7485],1.),
        ([50,0,0],[50,-1,2],2.3669),([50,-1,2],[50,0,0],2.3669),
        ([50,2.49,-.001],[50,-2.49,.0009],7.1792),
        ([50,2.49,-.001],[50,-2.49,.001],7.1792),
        ([50,2.49,-.001],[50,-2.49,.0011],7.2195),
        ([50,2.49,-.001],[50,-2.49,.0012],7.2195),
        ([50,-.001,2.49],[50,.0009,-2.49],4.8045),
        ([50,-.001,2.49],[50,.001,-2.49],4.8045),
        ([50,-.001,2.49],[50,.0011,-2.49],4.7461),
        ([50,2.5,0],[50,0,-2.5],4.3065),([50,2.5,0],[73,25,-18],27.1492),
        ([50,2.5,0],[61,-5,29],22.8977),([50,2.5,0],[56,-27,-3],31.9030),
        ([50,2.5,0],[58,24,15],19.4535),([50,2.5,0],[50,3.1736,.5854],1.),
        ([50,2.5,0],[50,3.2972,0],1.),([50,2.5,0],[50,1.8634,.5757],1.),
        ([50,2.5,0],[50,3.2592,.3350],1.),
        ([60.2574,-34.0099,36.2677],[60.4626,-34.1751,39.4387],1.2644),
        ([63.0109,-31.0961,-5.8663],[62.8187,-29.7946,-4.0864],1.2630),
        ([61.2901,3.7196,-5.3901],[61.4292,2.2480,-4.9620],1.8731),
        ([35.0831,-44.1164,3.7933],[35.0232,-40.0716,1.5901],1.8645),
        ([22.7233,20.0904,-46.6940],[23.0331,14.9730,-42.5619],2.0373),
        ([36.4612,47.8580,18.3852],[36.2715,50.5065,21.2231],1.4146),
        ([90.8027,-2.0831,1.4410],[91.1528,-1.6435,.0447],1.4441),
        ([90.9257,-.5406,-.9208],[88.6381,-.8985,-.7239],1.5381),
        ([6.7747,-.2908,-2.4247],[5.8714,-.0985,-2.2286],.6377),
        ([2.0776,.0795,-1.1350],[.9033,-.0636,-.5514],.9082)]
    error=max(abs(float(delta(np.array(a),np.array(b)))-expected) for a,b,expected in pairs)
    assert error<1e-4,error
    gt=np.zeros((32,32),bool);gt[8:24,8:24]=True
    sc=scope_scores(gt,gt)
    assert sc['iou']==1. and sc['COR']==0. and scope_scores(np.zeros_like(gt),gt)['recall']==0.
    leaky=gt.copy();leaky[0:4,0:8]=True
    assert abs(scope_scores(leaky,gt)['COR']-(32./256.))<1e-9
    c_img=np.full((32,32,3),(220,40,80),dtype=np.uint8)
    c_rep,c_ratio,c_k=cluster_part_color(c_img,gt)
    assert c_rep==(220,40,80) and c_ratio==1. and c_k==1
    a=np.zeros((32,32,3),dtype=np.float32); a[:,:,0]=50
    score,n=local_ssim(a,a,gt);assert abs(score-1.)<1e-7 and n>0
    return dict(Sharma_reference_pairs=34,CIEDE2000_max_abs_error=error,scope_checks_passed=True,SSIM_identity_passed=True)

if __name__=='__main__': print(tests())
