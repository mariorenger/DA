import warnings; warnings.filterwarnings("ignore")
import pickle
from pgmpy.example_models import list_models, load_model
out={}
for n in list_models():
    if n.startswith('bnrep/') or n in ['bnlearn/asia','bnlearn/sachs','bnlearn/child','bnlearn/insurance','bnlearn/alarm','bnlearn/hepar2','bnlearn/cancer','bnlearn/survey','bnlearn/earthquake','bnlearn/hailfinder','bnlearn/win95pts','bnlearn/andes','bnlearn/diabetes']:
        try:
            m=load_model(n); out[n]=(list(m.nodes()),list(m.edges()))
        except Exception as e: pass
    if len(out)%20==0: pickle.dump(out,open('graphs_all.pkl','wb'))
pickle.dump(out,open('graphs_all.pkl','wb')); print(len(out))
