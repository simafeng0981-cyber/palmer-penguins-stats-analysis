import streamlit as st, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
URL="https://raw.githubusercontent.com/allisonhorst/palmerpenguins/main/inst/extdata/penguins.csv"
st.set_page_config("Penguin Lab",layout="wide"); st.title("🐧 Penguin Lab")
df=st.cache_data(pd.read_csv)(URL); d=df.dropna()
num=["bill_length_mm","bill_depth_mm","flipper_length_mm","body_mass_g"]
t1,t2,t3,t4=st.tabs([ "Data Explorer", "Visuals", "Probability", "Hypothesis Lab" ])
with t1:
    sp=st.multiselect("Species",sorted(d.species.unique()),sorted(d.species.unique()))
    v=df[df.species.isin(sp)]
    if st.checkbox("Only rows with missing values"): v=v[v.isna().any(axis=1)]
    if st.checkbox("Only outliers"):
        c=st.selectbox("Outlier variable",num); q1,q3=v[c].quantile([.25,.75]); i=q3-q1
        v=v[(v[c]<q1-1.5*i)|(v[c]>q3+1.5*i)]
    st.dataframe(v); st.dataframe(v.describe())
with t2:
    kind=st.selectbox("Chart",["Histogram","Box plot","Bar chart","Scatter","Heatmap"])
    x=st.selectbox("X",num,2); y=st.selectbox("Y",num,3); fig,ax=plt.subplots()
    if kind=="Histogram": sns.histplot(d,x=x,hue="species",ax=ax)
    elif kind=="Box plot": sns.boxplot(d,x="species",y=y,hue="sex",ax=ax)
    elif kind=="Bar chart": sns.countplot(d,x="island",hue="species",ax=ax)
    elif kind=="Scatter": sns.scatterplot(d,x=x,y=y,hue="species",ax=ax)
    else: sns.heatmap(d[num].corr(),annot=True,ax=ax)
    st.pyplot(fig)
with t3:
    s=st.selectbox("Species ",d.species.unique()); i=st.selectbox("Island",d.island.unique()); sex=st.radio("Sex",["male","female"])
    st.write(f"Basic: {(d.species==s).mean():.3f} | Complement: {(d.species!=s).mean():.3f}")
    st.write(f"Joint with sex: {((d.species==s)&(d.sex==sex)).mean():.3f} | Given island: {(d[d.island==i].species==s).mean():.3f}")
    n=st.slider("Binomial n",1,50,10); k=st.slider("k",0,n,min(3,n))
    st.write(f"P(X = {k}) = {stats.binom.pmf(k,n,(d.species==s).mean()):.4f}")
    a=d[d.species==s].body_mass_g; lim=st.number_input("Mass (g)",2500,6500,4000)
    st.write(f"Normal P(mass > {lim}) = {stats.norm.sf(lim,a.mean(),a.std()):.4f}")
with t4:
    alpha=st.selectbox("Alpha",[0.01,0.05,0.10],1)
    test=st.selectbox("Test",["One-sample t","Male vs female t","ANOVA","Chi-square","Pearson","Spearman"])
    c=st.selectbox("Variable",num,3)
    if test=="One-sample t": p=stats.ttest_1samp(d[c],st.number_input("Test mean",value=float(round(d[c].mean())))).pvalue
    elif test=="Male vs female t": p=stats.ttest_ind(d[d.sex=="male"][c],d[d.sex=="female"][c],equal_var=False).pvalue
    elif test=="ANOVA": p=stats.f_oneway(*[g[c] for _,g in d.groupby("species")]).pvalue
    elif test=="Chi-square": p=stats.chi2_contingency(pd.crosstab(d.species,d.island))[1]; st.caption("Uses species and island")
    else:
        c2=st.selectbox("Second variable",num,2); res=(stats.pearsonr if test=="Pearson" else stats.spearmanr)(d[c],d[c2])
        p=res.pvalue; st.write(f"r = {res.statistic:.3f}")
    st.metric("P-value",f"{p:.3g}")
    st.success( "Significant: reject H0") if p<alpha else st.info("Not significant: fail to reject H0" )
