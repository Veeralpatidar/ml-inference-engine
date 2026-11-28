from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def train():
 x,y=load_digits(return_X_y=True);a,b,c,d=train_test_split(x,y,test_size=.25,random_state=42,stratify=y)
 model=make_pipeline(StandardScaler(),LogisticRegression(max_iter=1000,random_state=42));model.fit(a,c);return model,b,d
