"""Reproducible diagnostic figures. Source values are the post-lock tables."""
from data3 import OUT, CUTS, HERE
import os
os.environ.setdefault("MPLCONFIGDIR",str(HERE/".venv"/"mpl-cache"))
from compare import GLM, RATE, check_lock
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

INK="#18324A"
SOFT="#496079"
BORDER="#DCE5EA"
TEAL="#007C75"
BLUE="#425AB3"
FOLDER=OUT/"figures"
plt.rcParams.update({"font.family":"Malgun Gothic","font.size":10.5,"axes.unicode_minus":False,
                    "text.color":INK,"axes.labelcolor":SOFT,"xtick.color":SOFT,"ytick.color":INK,
                    "axes.edgecolor":BORDER,"axes.spines.right":False,"axes.spines.top":False,
                    "axes.spines.left":False,"axes.titlelocation":"left","axes.titleweight":"bold",
                    "axes.titlesize":13,"axes.titlepad":15,"axes.axisbelow":True,
                    "xtick.major.size":0,"ytick.major.size":0,"xtick.major.pad":7,"ytick.major.pad":7})

def data(name):
    return pd.read_csv(OUT/(name+".csv"))


def name(n):
    if n in ["constant",GLM,RATE]:
        return {"constant":"상수",GLM:"GLM",RATE:"손해분리 요율표"}[n]
    family,view,route=n.split("_")
    return " · ".join(["LightGBM" if family=="lgb" else "MLP","전체" if view=="full" else "구간",
                       "직접" if route=="direct" else "분리"])


def color(n):
    return TEAL if n.startswith("lgb") else BLUE if n.startswith("mlp") else SOFT


def layout(title,note,w=13,h=7):
    fig=plt.figure(figsize=(w,h),facecolor="white")
    fig.text(.045,.92,title,fontsize=19,fontweight="bold")
    fig.text(.045,.865,note,fontsize=11,color=SOFT)
    return fig


def finish(fig,stem,foot):
    fig.text(.045,.045,foot,fontsize=10,color=SOFT)
    fig.savefig(FOLDER/(stem+".png"),dpi=145,facecolor="white")
    plt.close(fig)


def comparison(selected):
    t=data("model_comparison").set_index("model").drop("constant").sort_values("holdout_deviance")
    pairs=data("paired_differences").query('contrast=="primary" and metric=="deviance"')
    fig=layout("순보험료 예측 오차와 모형 간 차이",
               "고정 평가 계약 135,598건   ·   노출량 가중 Tweedie 편차(p=1.5)   ·   값이 작을수록 예측 오차가 작음",14,7.2)
    ax=fig.add_axes([.194,.19,.277,.54])
    ax.set_title("평가 편차")
    for i,(n,row) in enumerate(t.iterrows()):
        value=row.holdout_deviance
        ax.hlines(i,87.7,value,color=BORDER,lw=2)
        ax.scatter(value,i,color=color(n),s=62,marker="D" if n in selected else "o",zorder=3)
        ax.text(value+.25,i,f"{value:.2f}",va="center",color=color(n),fontsize=10)
    ax.set_yticks(range(len(t)),[name(n) for n in t.index],fontsize=10)
    ax.set(xlim=(87.7,97.5),ylim=(len(t)-.4,-.6),xticks=[88,90,92,94,96])
    ax.grid(axis="x",color=BORDER,lw=.65)
    ax=fig.add_axes([.675,.19,.274,.54])
    ax.set_title("대표 모형 편차 - 기준 편차")
    ax.grid(axis="x",color=BORDER,lw=.65)
    ax.axvline(0,color=INK,lw=1.25)
    labs=[]
    for i,r in enumerate(pairs.itertuples()):
        c=color(r.left)
        ax.plot([r.low,r.high],[i,i],color=c,lw=2,marker="|",ms=9)
        ax.scatter(r.estimate,i,s=62,marker="D",color=c,zorder=3)
        ax.text((r.low+r.high)/2,i-.19,f"{r.estimate:+.2f}   [{r.low:.2f}, {r.high:.2f}]",
                va="center",ha="center",fontsize=9.3,color=c,bbox=dict(fc="white",ec="none",pad=1.2))
        labs.append(("LightGBM" if r.left.startswith("lgb") else "MLP")+" - "+name(r.right))
    ax.set_yticks(range(4),labs,fontsize=10)
    ax.set(xlim=(-5.7,12.3),ylim=(3.45,-.68),xticks=[-4,0,4,8,12])
    ax.set_xlabel("음수이면 대표 모형의 편차가 더 작음",labelpad=9)
    finish(fig,"01_comparison","마름모는 개발 검증으로 고른 대표 모형입니다. 구간은 같은 계약을 2,000회 복원추출한 개별 95% 구간이며 재학습에 따른 변동은 포함하지 않습니다.")


def tail(selected):
    tab=data("large_loss_stress")
    models=[GLM,RATE,*selected,"lgb_bands_direct"]
    cases=["all","subtract_1_claims","subtract_2_claims"]
    labs=["모든 손해","최고액 1건 차감","상위 2건 차감"]
    fig=layout("대형 청구가 오차와 총손해액 예측에 미친 영향",
          "공식 평가에는 모든 손해를 포함함   ·   민감도 분석에서는 계약과 예측을 그대로 두고 해당 청구액만 차감함",13.5,6.9)
    for j,(metric,title) in enumerate([("gap_vs_glm","GLM과의 편차 차이"),("oe","관측손해액 ÷ 기대손해액")]):
        ax=fig.add_axes([.185+j*.43,.235,.35,.47])
        ax.set_title(title)
        ax.grid(axis="x",color=BORDER,lw=.7)
        ax.axvline(0 if not j else 1,color=INK,lw=1.1)
        df=tab.pivot(index="model",columns="scenario",values=metric).loc[models,cases]
        for i,n in enumerate(models):
            x=df.loc[n].to_numpy()
            ax.hlines(i,min(x),max(x),lw=2,color="#CBD9E1")
        for k,(shade,marker) in enumerate(zip([INK,"#DA8759",TEAL],["o","s","D"])):
            ax.scatter(df.iloc[:,k],np.arange(len(models)),s=62,c=shade,marker=marker,
                       edgecolors="white",linewidths=.7,label=labs[k],zorder=3)
        ax.set_yticks(range(len(models)),[name(n) for n in models] if not j else [])
        ax.set_ylim(len(models)-.38,-.62)
        if j:
            ax.set_xlim(.945,1.635)
            ax.set_xlabel("1보다 크면 총손해액 과소예측",labelpad=8)
        else:
            ax.set_xlim(-2.4,3)
            ax.set_xlabel("음수이면 GLM보다 편차가 작음",labelpad=8)
            fig.legend(*ax.get_legend_handles_labels(),loc="center",bbox_to_anchor=(.53,.105),
                       ncol=3,frameon=False)
    finish(fig,"02_large_losses","GLM 자체의 편차 차이는 세 경우 모두 0입니다. 전체 변수 분리 모형 두 개와 평가 편차가 가장 작았던 구간 변수 직접 모형을 함께 표시했습니다.")


def groups(selected):
    t=data("holdout_cells")
    cmap=LinearSegmentedColormap.from_list("balance",["#17618A","#F9F9F4","#BB4D28"])
    norm=TwoSlopeNorm(vmin=0,vcenter=1,vmax=2)
    fig=layout("운전자 연령과 할인·할증에 따른 손해액 보정",
        "평가 표본의 관측손해액 ÷ 기대손해액   ·   1보다 크면 과소예측   ·   색의 범위는 0~2로 제한하고 실제 비율을 숫자로 표시함",15,6.4)
    for j,n in enumerate([GLM,RATE,*selected]):
        sub=t[t.model==n].set_index(["driver_age","bonus_malus"])
        ages,bonuses=CUTS["DrivAge"][1],CUTS["BonusMalus"][1]
        ax=fig.add_axes([.082+.23*j,.235,.21,.49])
        ax.set_title(name(n),fontsize=12)
        mat=sub.oe.unstack().loc[ages,bonuses].to_numpy()
        im=ax.imshow(mat,norm=norm,cmap=cmap,aspect="auto")
        ax.set_yticks(range(7),ages if j==0 else [])
        ax.set_xticks(range(5),["≤50","51~74","75~99","100","101+"],fontsize=9)
        for a,age in enumerate(ages):
            for b,bonus in enumerate(bonuses):
                val=mat[a,b]
                sparse=sub.loc[(age,bonus),"sparse"]
                ax.text(b,a,f"{val:.2f}"+("*" if sparse else ""),ha="center",va="center",
                        color="white" if val<.35 or val>1.65 else INK,fontsize=9)
        if j==0:
            ax.set_ylabel("운전자 연령",labelpad=9)
    cb=fig.colorbar(im,cax=fig.add_axes([.37,.12,.29,.023]),orientation="horizontal",extend="max")
    cb.set_ticks([0,.5,1,1.5,2])
    finish(fig,"03_cells","* 개발 청구가 50건 미만인 집단입니다. 열은 할인·할증 지표 구간입니다.")


def explain(selected):
    df=data("permutation_importance")
    profile=data("partial_dependence")
    names={"DrivAge":"운전자 연령","VehAge":"차량 연식","BonusMalus":"할인·할증","Density":"인구 밀도",
           "VehPower":"차량 출력","VehBrand":"브랜드","VehGas":"연료","Area":"거주지 유형","Region":"지역"}
    fig=layout("두 대표 모형이 위험요인에 반응하는 방식",
               "동일 계약의 변수 하나를 섞어 오차 증가량을 측정하고, 나머지 입력을 유지한 채 요인별 평균 예측값을 계산함",14,7.4)
    ax=fig.add_axes([.135,.215,.31,.50])
    order=df.groupby("feature").mean_change.mean().sort_values(ascending=False).index
    ax.set_title("변수 순열에 따른 평가 편차 증가량")
    for j,n in enumerate(selected):
        sub=df[df.model==n].set_index("feature").loc[order]
        y=np.arange(len(order))+.115*(2*j-1)
        ax.hlines(y,sub.min_change,sub.max_change,color=color(n),lw=1.6)
        ax.scatter(sub.mean_change,y,s=28,color=color(n),zorder=3)
    ax.set_yticks(range(len(order)),[names[c] for c in order])
    ax.invert_yaxis()
    ax.axvline(0,lw=.8,color=SOFT)
    ax.set_xscale("symlog",linthresh=1)
    ax.set_xticks([-2,0,1,5,10,40],["-2","0","1","5","10","40"])
    ax.set_xlabel("점은 5회 평균, 선은 최솟값과 최댓값  ·  대칭 로그 축",labelpad=9,fontsize=9)
    for j,feat in enumerate(["BonusMalus","DrivAge"]):
        ax=fig.add_axes([.555,.49-.314*j,.39,.215])
        ax.set_title(names[feat]+"에 따른 상대 순보험료",pad=9,fontsize=12)
        for n in selected:
            sub=profile[(profile.feature==feat)&(profile.model==n)]
            ax.plot(pd.to_numeric(sub.level),sub.relative,color=color(n),lw=2,marker="o",ms=3)
        ax.axhline(1,ls="--",color=SOFT,lw=.85)
        ax.grid(axis="y",color=BORDER,lw=.6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v,p:f"{v:g}배"))
    handles=[Line2D([0],[0],lw=3,color=color(n),label=name(n)) for n in selected]
    fig.legend(handles=handles,loc="center",bbox_to_anchor=(.5,.80),ncol=2,frameon=False)
    finish(fig,"04_effects","상대 순보험료 기준은 평가 계약 12,000건의 노출량 가중 평균 예측값입니다. 변수 간 의존관계가 달라질 수 있어 인과효과로 해석할 수 없습니다.")


if __name__=="__main__":
    FOLDER.mkdir(exist_ok=True)
    lock=check_lock()
    chosen=[lock["selected"][a] for a in ["lgb","mlp"]]
    for plot in [comparison,tail,groups,explain]:
        plot(chosen)
