import sys,time,cascadio
t=time.time()
cascadio.step_to_glb(sys.argv[1],sys.argv[2],tol_linear=0.05,tol_angular=0.5)
print("ok",round(time.time()-t,1),"s")
