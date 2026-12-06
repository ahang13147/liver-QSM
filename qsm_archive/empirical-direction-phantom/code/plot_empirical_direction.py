"""Render matched V1/V2 and actual fields, complex-residual maps and known directional increments."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
import numpy as np

LABELS={"real":"实测六回波","baseline":"原始仿真","v1_C":"旧版局部噪声","v2_C":"新版实测残差增强",
        "v1_D":"旧版三项叠加","v2_D":"新版三项叠加","v2_A":"新版方向场","B":"气腔与体外场源"}
DIRECTIONS={4:"左 → 右",6:"右 → 左",9:"头 → 脚",13:"斜向"}
DARK="#15212c"

def configure():
    for path in [Path("C:/Windows/Fonts/msyh.ttc"),Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")]:
        if path.is_file():
            font_manager.fontManager.addfont(str(path))
            plt.rcParams["font.family"]=font_manager.FontProperties(fname=path).get_name()
            break
    plt.rcParams.update({"axes.unicode_minus":False,"figure.facecolor":"white","font.size":10})

def bounds(m,pad=6):
    return tuple(slice(max(0,int(k.min())-pad),min(n,int(k.max())+pad+1))
                 for k,n in zip(np.where(m),m.shape))

def data_panel(ax,a,m,space,cmap,limits,box):
    if a.shape != m.shape or not np.isfinite(a[m]).all():
        raise ValueError("Display geometry or values invalid")
    cm=plt.get_cmap(cmap).copy();cm.set_bad(DARK)
    ax.imshow(np.ma.masked_where(~m[box].T,a[box].T),origin="lower",interpolation="nearest",
              aspect=space[1]/space[0],vmin=limits[0],vmax=limits[1],cmap=cm)
    ax.set_axis_off()

def layout(cases,labels,title,note,wide=None):
    count=len(cases)
    width=wide or len(labels)*2.34+.8
    height=count*1.77+2.04
    fig=plt.figure(figsize=(width,height))
    fig.text(.025,1-.15/height,title,fontsize=17,va="top",weight="bold")
    fig.text(.025,1-.62/height,note,fontsize=10,va="top",color="#354a5a")
    gs=fig.add_gridspec(count,len(labels),left=.075,right=.992,top=1-1.25/height,
                        bottom=.76/height,wspace=.035,hspace=.055)
    axes=[]
    for i,d in enumerate(cases):
        row=[]
        for j,title in enumerate(labels):
            ax=fig.add_subplot(gs[i,j])
            if j==0:
                box=gs[i,j].get_position(fig)
                fig.text(.042,(box.y0+box.y1)/2,f"{int(d['id']):03d} 号\n第 {int(d['z'])} 层",
                         va="center",ha="center",fontsize=10)
            if i==0: ax.set_title(title,fontsize=11,pad=4)
            row.append(ax)
        axes.append(row)
    return fig,axes

def bar(fig,cmap,limits,unit,ticks):
    size=fig.get_size_inches()
    cax=fig.add_axes([.33,.48/size[1],.34,.1/size[1]])
    cb=fig.colorbar(ScalarMappable(norm=Normalize(*limits),cmap=cmap),cax=cax,orientation="horizontal",
                    extend="max" if limits[0]==0 else "both",ticks=ticks)
    cb.ax.tick_params(length=2,pad=1,labelsize=9)
    cb.set_label(unit,labelpad=2)
    cb.outline.set_linewidth(.45)

def render(cases,out,residual,detail=False):
    groups=(["real","baseline","v1_C","v2_C","v2_D"] if residual
            else ["real","baseline","v1_D","v2_A","v2_C","v2_D"])
    limits,cmap=((0,35),"magma") if residual else ((-1.5,1.5),"gray")
    title=("从单侧噪声团到实测残差增强" if residual else "实测、原始仿真与两版增强的拟合总场")
    note=("相同解剖位置，固定 0–35% 色标。颜色表示六回波的归一化复数拟合残差。"
          if residual else "同一病例的各组显示相同切层，所有图使用窗位 0 ppm、窗宽 3 ppm。")
    fig,axes=layout(cases,[LABELS[g] for g in groups],title,note)
    for d,row in zip(cases,axes):
        box=bounds(d["original_roi"])
        for g,ax in zip(groups,row):
            support=d["roi"] if g in ("v1_D","v2_D","B") else d["original_roi"]
            arr=d[g+"_res"]*100 if residual else d[g]
            data_panel(ax,arr,support,d["spacing"][:2],cmap,limits,box)
    bar(fig,cmap,limits,"六回波归一化复数拟合残差（%）" if residual else "拟合总场（ppm）",
        [0,10,20,30,35] if residual else [-1.5,0,1.5])
    name="echo_residual_comparison" if residual else "fitted_comparison"
    if detail:name+=f"_{int(cases[0]['id']):03d}"
    fig.savefig(out/(name+".png"),dpi=175,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)

def directions(cases,out):
    fig,axes=plt.subplots(len(cases),2,figsize=(8.4,7.5),squeeze=False)
    fig.subplots_adjust(left=.13,right=.988,top=.83,bottom=.11,wspace=.03,hspace=.08)
    fig.text(.03,.972,"四种方向的单侧场增量",fontsize=17,weight="bold",va="top")
    fig.text(.03,.903,"显示实际加入的总场变化，全部使用同一色标。正值为场升高。",fontsize=10)
    axes[0,0].set_title("轴位（左 → 右，后 → 前）",fontsize=11)
    axes[0,1].set_title("冠状位（左 → 右，脚 → 头）",fontsize=11)
    for d,row in zip(cases,axes):
        idx=int(d["id"])
        for k,ax in enumerate(row):
            name,mask=("direction_ax","roi") if k==0 else ("direction_cor","cor_roi")
            spacing=d["spacing"][[0,1 if k==0 else 2]]
            data_panel(ax,d[name],d[mask],spacing,"RdBu_r",(-.25,.25),bounds(d[mask]))
        pos=row[0].get_position()
        fig.text(.069,(pos.y0+pos.y1)/2,f"{idx:03d} 号\n{DIRECTIONS.get(idx,'')}",ha="center",va="center",fontsize=10)
    bar(fig,"RdBu_r",(-.25,.25),"已知单侧场增量（ppm）",[-.25,0,.25])
    fig.savefig(out/"directional_increments.png",dpi=165)
    plt.close(fig)

def texture_zoom(case,out):
    """Fixed liver-to-midline window; apply the same high-pass and cluster definition as scoring."""
    from scipy import ndimage as ndi
    from matplotlib.colors import ListedColormap
    mask=case["roi"].astype(bool)
    dx=case["spacing"][:2]
    liver=case["liver"].astype(bool)&mask
    if not liver.any():
        return
    center=(np.median(np.nonzero(liver),axis=1)+np.median(np.nonzero(mask),axis=1))/2
    widths=np.round(np.array([155.,105.])/dx).astype(int)
    box=[]
    for mid,width,n in zip(center,widths,mask.shape):
        lo=int(np.clip(round(mid-width/2),0,max(0,n-width)))
        box.append(slice(lo,min(lo+width,n)))
    box=tuple(box)
    core=ndi.distance_transform_edt(mask,sampling=dx)>2
    norm=ndi.gaussian_filter(mask.astype("f4"),sigma=6/dx,mode="constant")
    groups=["real","v1_C","v2_C"]
    fig,axes=plt.subplots(2,3,figsize=(9.5,5.6))
    fig.subplots_adjust(left=.105,right=.985,top=.79,bottom=.12,hspace=.06,wspace=.035)
    fig.text(.025,.97,f"{int(case['id']):03d} 号同位置局部纹理",fontsize=17,weight="bold",va="top")
    fig.text(.025,.88,"固定肝区至腹部中线之间的 155 × 105 mm 视野。下排在整层去除 6 mm 慢变分量后选取最高 10%。",fontsize=9.5)
    cmap=ListedColormap(["#22303b","#aebbc5","#e8a31a","#10b7a2"])
    guide=["灰  小片或散点","橙  连通面积 ≥6 mm²","青  面积 ≥6 mm² 且长短轴比 ≥3"]
    for j,g in enumerate(groups):
        values=case[g+"_res"]
        data_panel(axes[0,j],values*100,mask,dx,"magma",(0,35),box)
        axes[0,j].set_title(LABELS[g],fontsize=11,pad=4)
        centered=values-ndi.gaussian_filter(np.where(mask,values,0),sigma=6/dx,mode="constant")/np.maximum(1.e-5,norm)
        selected=(centered>np.percentile(centered[core],90))&core
        lab,n=ndi.label(selected,structure=np.ones((3,3),bool))
        xx,yy=np.nonzero(selected)
        labels=lab[xx,yy]
        sz=np.bincount(labels,minlength=n+1)[1:]
        xx=xx*dx[0];yy=yy*dx[1]
        def mean(arr): return np.bincount(labels,weights=arr,minlength=n+1)[1:]/sz
        vx=np.maximum(0,mean(xx**2)-mean(xx)**2)+dx[0]**2/12
        vy=np.maximum(0,mean(yy**2)-mean(yy)**2)+dx[1]**2/12
        co=mean(xx*yy)-mean(xx)*mean(yy)
        disc=np.sqrt((vx-vy)**2+4*co**2)
        large=sz*dx.prod()>=6
        elongated=(vx+vy+disc)>=9*np.maximum(vx+vy-disc,1.e-15)
        lut=np.r_[0,1+large.astype("u1")+(large&elongated).astype("u1")]
        axes[1,j].imshow(np.ma.masked_where(~core[box].T,lut[lab[box]].T),origin="lower",interpolation="nearest",
                         cmap=cmap,vmin=0,vmax=3,aspect=dx[1]/dx[0])
        axes[1,j].set_facecolor("white")
        axes[1,j].set_axis_off()
    for k,label in enumerate(("拟合残差\n0–35%","高残差\n连通区域")):
        p=axes[k,0].get_position()
        fig.text(.052,(p.y0+p.y1)/2,label,ha="center",va="center",fontsize=10)
    for x,txt,color in zip((.18,.41,.74),guide,("#60778a","#985b00","#007d70")):
        fig.text(x,.062,txt,color=color,ha="center",va="center",fontsize=10)
    fig.savefig(out/"residual_texture_zoom.png",dpi=185,bbox_inches="tight",pad_inches=.12)
    plt.close(fig)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("experiment",type=Path)
    a=p.parse_args()
    cases=[]
    for f in sorted((a.experiment/"metrics").glob("case_*.npz")):
        with np.load(f) as data: cases.append(dict(data))
    if not cases: raise ValueError("No saved frames")
    configure()
    out=a.experiment/"figures";out.mkdir(exist_ok=True,parents=True)
    for residual in [True,False]:
        render(cases,out,residual)
        if len(cases)>1: render([next((d for d in cases if int(d["id"])==9),cases[0])],out,residual,True)
    directions(cases,out)
    texture_zoom(next((d for d in cases if int(d["id"])==9),cases[0]),out)

if __name__=="__main__":
    main()
