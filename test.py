#!/usr/bin/env python
# coding: utf-8

# In[1]:


from eigentopo import EigenProbe, ToricLattice


# In[2]:


from eigentopo import EigenProbe

vertices = [0, 1, 2, 3, 4]
edges    = [(0,1),(1,2),(1,3),(1,4),(2,3),(3,4)]

probe = EigenProbe.maxcut(
    vertices=vertices,
    edges=edges,
    n_steps=50,
    T=1.0,
    mixer_strength=5.0,
)

res = probe.run()
probe.plot_eigen_trajectories()


# In[3]:


from eigentopo import EigenProbe

vertices = [0, 1, 2, 3, 4]
edges    = [(0,1),(1,2),(1,3),(1,4),(2,3),(3,4)]

probe = EigenProbe.maxcut_prof_style(
    vertices=vertices,
    edges=edges,
    n_steps=50,
    T=1.0,
)

res = probe.run()
probe.plot_eigen_trajectories()


# In[4]:


from eigentopo import EigenProbe, ToricLattice

lattice = ToricLattice.cube()

probe = EigenProbe.toric(
    lattice=lattice,
    n_steps=20,
    T=1.0,
    J_e=1.0,
    J_m=1.0,
)

res = probe.run()
probe.plot_eigen_trajectories(radial_separation=True, radial_scale=50.0)


# In[7]:


from eigentopo import ToricLattice
from eigentopo.toric_bands import compute_toric_bands
from eigentopo.plotting import plot_toric_bands

# 1) Use existing cube lattice
lattice = ToricLattice.cube()

# 2) Compute bands (this should be VERY fast)
bands = compute_toric_bands(
    lattice=lattice,
    J_e=1.0,
    J_m=1.0,
    n_steps=200,
)

# 3) Plot bands (top 100 most degenerate bands)
plot_toric_bands(bands, max_bands=100)


# In[5]:


from eigentopo import ToricLattice
from eigentopo.toric_bands import compute_toric_bands
from eigentopo.plotting import plot_toric_bands

# 1) Build icosahedron lattice (counts-only)
lat_ico = ToricLattice.icosahedron()

# 2) Compute bands – this should still be very fast
bands_ico = compute_toric_bands(
    lattice=lat_ico,
    J_e=1.0,
    J_m=1.0,
    n_steps=300,      # you can use higher resolution, still cheap
)

# 3) Plot (maybe limit to top 200 bands so it’s not too dense)
plot_toric_bands(
    bands_ico,
    max_bands=200,
    use_log_deg=True,
)


# In[2]:


from eigentopo import ToricLattice
from eigentopo.toric_bands import compute_toric_bands
from eigentopo.plotting import plot_toric_bands

lattices = {
    "tetrahedron": ToricLattice.tetrahedron(),
    "octahedron": ToricLattice.octahedron(),
    "cube": ToricLattice.cube(),
    "dodecahedron": ToricLattice.dodecahedron(),
    "icosahedron": ToricLattice.icosahedron(),
    "soccer_ball": ToricLattice.soccer_ball(),
}

for name, lat in lattices.items():
    print(f"\n=== {name} ===")
    print(f"vertices: {len(lat.vertices)}, faces: {len(lat.faces)}")

    bands = compute_toric_bands(
        lattice=lat,
        J_e=1.0,
        J_m=1.0,
        n_steps=300,
    )

    # You can adjust max_bands so the figure is not too dense
    plot_toric_bands(
        bands,
        max_bands=100,     # for soccer_ball you might even drop to 150
        use_log_deg=True,
    )


# In[ ]:




