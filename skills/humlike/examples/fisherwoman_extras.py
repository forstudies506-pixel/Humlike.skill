# a harpoon standing in the ground beside her
a=np.array([4.3,GY,1.2]); b=np.array([3.7,7.2,.2]); d=(b-a)/np.linalg.norm(b-a)
tubeM([a+(b-a)*t for t in np.linspace(0,1,30)],.10,EX['shaft'])
tubeM([b+d*t for t in np.linspace(-.1,1.7,14)],np.interp(np.linspace(0,1,14),[0,.35,.4,1],[.12,.10,.30,.01]),EX['iron'],flat=.3)
