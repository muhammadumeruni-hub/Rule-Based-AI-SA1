# Rule-based AI implementation for car evaluation.
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import matplotlib.pyplot as plt
from time import perf_counter

ROOT = Path(__file__).resolve().parent if '__file__' in globals() else Path('.')
COLS = ['buying','maint','doors','persons','lug_boot','safety','class']
LABELS = ['unacc','acc','good','vgood']
COST = {'vhigh':0,'high':1,'med':2,'low':3}

def hierarchical(r):
    # Safety and capacity must both be met, regardless of how well other criteria perform.
    if r.safety == 'low' or r.persons == '2':
        return 'unacc'
    cost = COST[r.buying] + COST[r.maint]
    comfort = (r.doors != '2') + (r.lug_boot != 'small') + (r.persons == 'more')
    if cost <= 1 or (r.safety == 'med' and comfort == 0):
        return 'unacc'
    if r.safety == 'high' and cost >= 4 and comfort >= 2:
        return 'vgood'
    if cost >= 4 and comfort >= 1:
        return 'good'
    return 'acc'

def weighted(r):
    # The weights and thresholds are set manually rather than learned from the data.
    score = (15*COST[r.buying]/3 + 15*COST[r.maint]/3
             + 10*{'2':0,'3':1,'4':2,'5more':3}[r.doors]/3
             + 20*{'2':0,'4':1,'more':2}[r.persons]/2
             + 10*{'small':0,'med':1,'big':2}[r.lug_boot]/2
             + 30*{'low':0,'med':1,'high':2}[r.safety]/2)
    if score < 55: return 'unacc'
    if score < 75: return 'acc'
    if score < 85: return 'good'
    return 'vgood'

def main():
    df = pd.read_csv(ROOT/'car.data', names=COLS, dtype=str)
    assert len(df)==1728 and not df.isna().any().any() and not df.duplicated().any()
    df.to_csv(ROOT/'car_evaluation.csv', index=False)
    _, test = train_test_split(df, test_size=.2, random_state=42, stratify=df['class'])
    rows=[]
    for name, fn in [('Hierarchical',hierarchical),('Weighted',weighted)]:
        start=perf_counter()
        pred=[fn(r) for r in test.itertuples(index=False)]
        elapsed=perf_counter()-start
        p,r,f,_=precision_recall_fscore_support(test['class'],pred,labels=LABELS,average='macro',zero_division=0)
        rows.append(dict(algorithm=name,accuracy=accuracy_score(test['class'],pred),macro_precision=p,macro_recall=r,macro_f1=f,seconds=elapsed))
        cm=confusion_matrix(test['class'],pred,labels=LABELS)
        print(name,cm,sep='\n')
        pd.DataFrame(cm,index=LABELS,columns=LABELS).to_csv(ROOT/f'{name}_confusion.csv')
        test=test.assign(**{name:pred})
        fig,ax=plt.subplots(figsize=(5,4)); ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(4),LABELS); ax.set_yticks(range(4),LABELS); ax.set(xlabel='Predicted class',ylabel='Actual class',title=name+' confusion matrix')
        for i in range(4):
            for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
        fig.tight_layout(); fig.savefig(ROOT/f'{name}_confusion.png',dpi=180); plt.close(fig)
    results=pd.DataFrame(rows); results.to_csv(ROOT/'experimental_results.csv',index=False); test.to_csv(ROOT/'test_predictions.csv',index=False)
    print(results.to_string(index=False)); print(test['class'].value_counts())
    ax=results.set_index('algorithm').drop(columns='seconds').plot.bar(rot=0,ylim=(0,1),figsize=(7,4)); ax.set_ylabel('Score'); ax.legend(loc='upper right',fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(ROOT/'comparison.png',dpi=180); plt.close(ax.figure)
if __name__=='__main__': main()
