import numpy as np

data = np.load('embedings.npz')

print(len(data))

l = data['Names']
e = data['Embeddings']
#e1 = e[0]
#e2 = e[1]
print(l)
print(e)
#print(e2)
