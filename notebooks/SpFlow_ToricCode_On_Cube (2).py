import numpy as np
import matplotlib.pyplot as plt

vbin = np.vectorize(bin)

def bits_count(n):
    return bin(n).count('1')

bits_vcount = np.vectorize(bits_count)

def apply_x_cluster(state, qubits):
    mask = sum(1 << q for q in qubits)
    indices = np.arange(state.size, dtype=np.uint64)
    return state[indices ^ mask]

def apply_z_cluster(state, qubits):
    mask = sum(1 << q for q in qubits)
    indices = np.arange(state.size, dtype=np.uint64)
    flips = np.bitwise_and(indices, mask)
    phases = bits_vcount(flips) & 1
    phase_factors = 1 - 2*phases   # turns {0,1} into {+1,-1}
    return state * phase_factors

def h_on_state(state,d1,d2):
    # d's are lists of stars and faces
    indices = np.arange(state.size, dtype=np.uint64)
    out = (len(d1) + len(d2))*state
    # applies star operators
    for s in d1:
        mask = sum(1 << q for q in s)
        out += state[indices ^ mask]
    # applies face operators
    for f in d2:
        mask = sum(1 << q for q in f)
        flips = np.bitwise_and(indices, mask)
        phase_factors = 1 - 2 * (bits_vcount(flips) & 1)
        out += state * phase_factors
    return 0.5 * out

def hr_on_state(state,nq):
    out = nq * state
    indices = np.arange(state.size, dtype=np.uint64)
    for n in range(nq):
        mask = 1 << n
        out += state[indices ^ mask]
    return out

def gram_schmidt(Q):
    U = []
    for q in Q:
        v = q
        for u in U:
            coeff = np.vdot(u,q)      # conjugate(u) ⋅ v   (scalar)
            v -= coeff * u          # elementwise complex ops
        norm = np.linalg.norm(v)
        if norm < 1e-16:
            raise ValueError("Linearly dependent input vectors.")
        u_new = v / norm
        U.append(u_new)
    return U

n_edges = 12
dm=2 ** n_edges
print(n_edges,dm)

#stars = {1:[0,3,4],2:[0,1,5],3:[1,2,6],4:[2,3,7],5:[4,8,11],6:[5,8,9],7:[6,9,10],8:[7,10,11]}
#faces = {1:[0,1,2,3],2:[0,4,5,8],3:[1,5,6,9],3:[1,5,6,9],4:[2,6,7,10],5:[3,4,7,11],6:[8,9,10,11]}

stars = [[0,3,4],[0,1,5],[1,2,6],[2,3,7],[4,8,11],[5,8,9],[6,9,10],[7,10,11]]
faces = [[0,1,2,3],[0,4,5,8],[1,5,6,9],[1,5,6,9],[2,6,7,10],[3,4,7,11],[8,9,10,11]]

n_eig = 4 # eig to be calculated
steps = np.linspace(0,1,num=50,endpoint = True)
iter = 40
print(steps)
data = []
x = []

for s in steps:
    # initialize Q
    RR=np.random.random((n_eig,dm))
    Q = [RR[i] for i in range(n_eig)]
    # starts the eig iterative 
    for it in range(iter):
        for w in Q[0:n_eig]:
            v = (1-s) * hr_on_state(w,n_edges) + s * h_on_state(w,stars,faces)
            Q.append(v)
        print(s,it+1,'length of Q ',len(Q))
        Q=gram_schmidt(Q)

        Mat=np.zeros((2*n_eig,2*n_eig))
        for j in range(2*n_eig):
            v = (1-s) * hr_on_state(Q[j],n_edges) + s * h_on_state(Q[j],stars,faces)
            for i in range(j,2 * n_eig):
                Mat[i,j] = np.vdot(Q[i],v) 
                Mat[j,i] = Mat[i,j]
        eg, ev = np.linalg.eigh(Mat)

        R=[]
        for i in range(n_eig):
            V = ev[:,i].T @ Q
            R.append(V)
        Q = R
        
        #diff = 0
        #for i in range(n_eig):
        #    V = (1-s) * hr_on_state(Q[i],n_edges) + s * h_on_state(Q[i],stars,faces)
        #    eig_test = np.vdot(Q[i],V)
        #    diff = np.vdot(eig_test*Q[i]-V,eig_test*Q[i]-V)
        #    print(it,'dif',diff,'eig',eig_test)

    for i in range(n_eig):
        x.append(s)
        data.append(eg[i])

plt.scatter(x,data)
plt.show()
