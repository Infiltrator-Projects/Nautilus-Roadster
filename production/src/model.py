"""Independent metric body, glasshouse, fittings and rotating wheel construction."""
from design import *
import numpy as np
from math import pi,cos,sin,sqrt
from collections import defaultdict
f=P['series']
dmc,van,coupe,fin,six=(f==i for i in (12,72,207,111,2003))
# length, half width, roof, radius, axles from nose, screen and rear deck stations
L,T,H,r,ax,B,C={
12:(4.216,.929,1.14,.317,[.836,3.249],1.202,3.54),
72:(3.93,.886,1.408,.31,[.748,3.148],.429,3.67),
207:(4.698,.893,1.399,.332,[.864,3.624],1.451,3.974),
111:(4.875,.897,1.49,.341,[.864,3.614],1.55,3.872),
2003:(6.75,1.12,1.30,.386,[.84,1.88,5.62],3.606,5.337)}[f]
def fittings_ini(k,v):
    lines=[]
    for front in [True,False]:
        x,y=lights(k,front)
        for d in (-1,1):
            for tag,delta,dy in [(('FORWARD' if front else 'BACKWARD'),0,0),('BLINKER',.09 if not fin else .04,.036)]:
                lines.append(f'$LIGHT_{tag} {d*(x+delta):.5f} {y+dy:.5f} {(L/2-.044)*(1 if front else -1):.5f}')
    return lines
def lights(k,front):
    if six:return (.581,.627) if front else (.585,.564)
    if van:return (.606,.712) if front else (.596,.729)
    if dmc:return (.609,.574) if front else (.575,.665)
    if fin:return (.674,.716) if front else (.646,.613)
    return (.606,.696 if '_fl_' in k else .669) if front else (.627,.765)
def unit(v):return v/np.maximum(1.e-15,np.linalg.norm(v,axis=-1,keepdims=True))
def base_shape(k,v,level):
    far=level!='main';obj='body';out=defaultdict(list)
    opened='cabriolet' in k or six
    sedan=fin and not opened and 'coupe' not in k
    top=H-(.069 if fin and not sedan else 0)
    def spans(a,b,n,m):return np.linspace(a,b,1+(m if far else n))
    S=[0,1]
    def patch(n,U,V,fn,aim,tex=lambda u,v:(u,v)):
        q=np.array([[fn(a,b) for a in U]for b in V],float)
        tx,ty,w,h=R[n]
        uv=(np.array([[tex(a,b) for a in U] for b in V])*[w,h]+[tx,ty])/1024
        ids=np.arange(len(U)*len(V)).reshape(len(V),len(U))
        face=np.stack([ids[:-1,:-1],ids[:-1,1:],ids[1:,1:],ids[1:,:-1]],-1).reshape(-1,4)[:,[[0,1,2],[0,2,3]]].reshape(-1,3)
        q=q.reshape(-1,3);uv=uv.reshape(-1,2)
        p=q[face];N=np.cross(p[:,1]-p[:,0],p[:,2]-p[:,0])
        keep=np.linalg.norm(N,axis=1)>1e-9;face=face[keep];N=unit(N[keep])
        if not len(face):return
        towards=aim(q[face].mean(1)) if callable(aim) else np.asarray(aim)
        flip=np.sum(N*towards,axis=1)<0;face[flip]=face[flip,::-1];N[flip]*=-1
        normals=np.zeros_like(q)
        for j in range(3):np.add.at(normals,face[:,j],N)
        normal=unit(normals)[face]
        p=q[face[:,::-1]].copy();p[:,:,2]=L/2-p[:,:,2]
        normal=normal[:,::-1].copy();normal[:,:,2]*=-1
        out[obj].append((p,uv[face[:,::-1]],normal))
    def box(n,x,y,z,w,h,l,front=None,back=None):
        for i in range(3):
            for d in [-1,1]:
                a,b=[j for j in range(3) if j!=i]
                def fn(u,v):
                    vec=np.array([x,y,z],float);size=[w,h,l]
                    vec[i]+=size[i]*d*.5;vec[a]+=size[a]*(u-.5);vec[b]+=size[b]*(.5-v)
                    return vec
                side=front if i==2 and d<0 else back if i==2 else None
                patch(side or n,S,S,fn,np.eye(3)[i]*d,lambda u,v:(1-u if i==2 and d==1 else u,v))
    def strip(n,points,radius,cross=(0,1,0)):
        p=np.array(points)
        t=unit(np.gradient(p,axis=0));a=unit(np.cross(t,cross));b=np.cross(t,a)
        patch(n,range(len(p)),np.linspace(0,2*pi,5),lambda i,z:p[i]+radius*(a[i]*sin(z)+b[i]*cos(z)),lambda x:x-p[((x[:,None]-p)**2).sum(-1).argmin(1)],lambda i,z:(i/(len(p)-1),z/(2*pi)))
    z0=.104;z1=L-.104
    def belt(s):
        heights=([.71,.86,.893,.946,.84] if not van and not dmc and not six else [.663,.857,.891,.908,.86] if van else [.54,.668,.729,.826,.815] if dmc else [.79,.89,.963,.898,.726])
        if fin:heights=[.88,.964,.979,.996,.948 if sedan else .82]
        return np.interp(s,[z0,ax[0],L*.48,ax[-1],z1],heights)
    def width(s,y):
        radii=(.103 if fin else .095 if coupe else .072)
        x=T-radii*max(0,1-min(s-z0,z1-s)/.664)**2
        if six:x*=.686+.31*max(np.exp(-((s-a)/.845)**2) for a in ax)
        return x-.087*max(0,1-(y-.17)/.34)**2-.039*max(0,(y-.65)/.34)**2
    def sill(s):
        t=min(abs(s-a) for a in ax)/(r*1.176)
        return .178+(2*r-.114)*sqrt(max(0,1-t*t))
    arcs=[[a-r*1.176*cos(t) for t in spans(0,pi,14 if not six else 10,6)]for a in ax]
    ss=sorted(set([z0,z1,B,C,L*.5,*[s for arc in arcs for s in arc]]))
    for d,n in [(1,'left'),(-1,'right')]:
        def side(s,t):
            y=sill(s)+(belt(s)-sill(s))*t
            return d*width(s,y),y,s
        patch(n,ss,spans(0,1,9,3),side,[d,0,0],lambda s,t:(s/L if d==1 else 1-s/L,1-side(s,t)[1]/(top*1.06)))
        for a,arc in zip(ax,arcs):
            patch('well',arc,S,lambda s,t:(d*(width(s,sill(s))*(1-t)+.46*t),sill(s),s),lambda p:([0,r,a]-p)*[0,1,1],lambda s,t:((s-a)/(2.36*r)+.5,t))
            patch('well',arc,S,lambda s,t:(d*.462,.178+(sill(s)-.178)*t,s),[d,0,0],lambda s,t:((s-a)/(2.36*r)+.5,t))
            if not far:strip('chrome' if fin or six else 'frontbar',[(d*(width(s,sill(s))+.009),sill(s)+.007,s)for s in arc],.013,(1,0,0))
        if not far:
            for y in [.317,.615 if not dmc else .546]:
                strip('chrome' if fin or six else 'black',[(d*(width(s,y)+.006),y,s) for s in np.linspace(ax[-2]+r*1.185,ax[-1]-r*1.185,10)],.015)
            for s in ([2.408,3.475] if sedan else [2.69 if not six else 4.156]):
                box('handle',d*width(s,belt(s)-.103),belt(s)-.103,s,.034,.034,.157)
            mx=width(B+.179,.876)
            box('black',d*(mx-.034),belt(B)+.021,B+.179,.232,.087,.056)
            box('frontbar',d*(mx+.066),belt(B)+.077,B+.179,.183,.11,.091,back='mirror')
    box('underside',0,.243,L/2,1.02,.135,L-.285)
    def crown(s,u):return (u*width(s,belt(s)),belt(s)+(.041 if dmc else .078)*(1-u*u),s)
    for a,b,n in [(z0,B,'bonnet'),(C,z1,'boot')]:
        us=sorted(set([a,b,*[s for s in ss if a<s<b],*spans(a,b,8,2)]))
        patch(n,us,spans(-1,1,14,5),crown,[0,1,0],lambda s,u:((s-a)/(b-a),.5+u*.497))
    if dmc and '_3_' not in k:
        for d in (-1,1):strip('black',[crown(s,d*.675)for s in spans(.198,B-.073,12,3)],.005)
        if '_1_' in k:box('black',.514,belt(.742)+.057,.742,.152,.012,.182)
    for d,s in [(-1,z0),(1,z1)]:
        front=d<0
        patch('nose' if front else 'tail',spans(-1,1,14,6),spans(0,1,6,2),lambda u,t:(u*width(s,.178+t*(belt(s)-.178)),.178+t*(crown(s,u)[1]-.178),s),(0,0,d),lambda u,t:(.5-.496*d*u,1-t))
        box('chrome' if fin or six else 'black' if dmc or van else 'frontbar',0,.348,s+d*.044,1.89*width(s,.35),.093 if fin else .149,.117)
        x,y=lights(k,front)
        for m in [-1,1]:
            w,h=(.174,.367) if fin and front else (.205,.204) if six else (.374,.16) if front else (.316,.143)
            def lamp(u,v):
                a,b=2*u-1,1-2*v
                return (m*(x+a*w*.5*(1-.099*b**4)),y+b*h*.5+(.031*a if coupe else 0),s+d*(.045+.024*(1-a*a)*(1-b*b)))
            patch('square' if front and fin else 'lamps' if front else 'lampL',spans(0,1,9,4),spans(0,1,6,2),lamp,[0,0,d])
            box('black',m*x,y,s+d*.017,w*.983,h*.977,.051)
            if coupe and front and '_fl_' not in k:box('chrome',m*x,y,s+d*.068,.022,h,.013)
            if sedan and not front:box('rearbar',m*.786,.984,L-.539,.09,.136,.87)
        if front:
            gw,gh,gy=(.724,.405,.683) if '3_5' in k else (.596,.532,.718) if fin else (.464,.543,.713) if six else (.761,.166,.574) if dmc else (.701,.139,.46) if van else (.777,.336,.669)
            box('chrome' if not dmc else 'black',0,gy,s-.037,gw+.048,gh+.033,.089,front='grille')
            if coupe:box('star',0,gy,s-.089,.216,.216,.022)
            if fin:
                strip('chrome',[(.054*cos(t),gy+gh*.5+.081+.054*sin(t),s-.066)for t in spans(0,2*pi,20,8)],.006,(0,0,1))
                box('chrome',0,gy+gh*.5+.029,s-.066,.018,.08,.019)
                for t in [pi/2,pi*7/6,pi*11/6]:strip('chrome',[(u*.054*cos(t),gy+gh*.5+.081+u*.054*sin(t),s-.066)for u in S],.005,(0,0,1))
            if not far and (fin or six):
                for x in np.linspace(-.19,.19,9):box('chrome',x,gy,s-.089,.008,gh,.012)
        box('black',0,.363 if front else .528,s+d*.05,.418,.109,.112,front='plate' if front else None,back='plate' if not front else None)
    if coupe:
        box('black',0,.309,.022,.98,.144,.046)
        for d in [-1,1]:
            box('black',d*.606,.32,.038,.219,.135,.077)
            box('chrome',d*.606,.334,.002,.172,.019,.013)
            if not far:
                for y in [.289,.338,.369]:box('black',d*.31,y,.001,.34,.014,.012)
                strip('chrome',[(d*width(s,belt(s)-.077),belt(s)-.075,s) for s in spans(1.229,4.07,23,6)],.01)
    if six:
        for d in (-1,1):
            for u in ([] if far else [.65,.71,.77]):
                strip('chrome',[np.array(crown(s,d*u))+[0,.007,0] for s in spans(.231,3.412,16,4)],.009)
            box('chrome',d*.419,.388,.051,.069,.284,.104)
    if dmc:
        for d in (-1,1):
            box('black',d*.609,.574,.028,.014,.179,.03)
            box('black',d*.606,.65,L-.08,.475,.278,.05)
    obj='glass'
    def contour(d,u,t):
        z=B+t*(.51 if fin else .604 if van else .815 if dmc else .68 if coupe else .226) if d==1 else C-t*(.442 if fin else .095 if van else 1.007 if dmc else .834)
        x=u*(width(z,belt(z))-t*(.093 if van else .149))
        return np.array([x,(1-t)*belt(z)+(top-.071)*t+(.052+.017*t)*(1-u*u),z-d*.057*(1-u*u)])
    for d,n in [(1,'wind'),(-1,'rear')]:
        if opened and d<0:continue
        patch(n,spans(-1,1,12,5),spans(0,1,6,2),lambda u,t:contour(d,u,t),(0,.41,-d),lambda u,t:(.5+.497*u*d,1-t))
        for sign in [-1,1]:
            strip('chrome' if fin or six else 'black',[contour(d,sign,t)for t in spans(0,1,6,1)],.019,(1,0,0))
        if not far:
            for t in [0,1]:strip('chrome' if fin or six else 'black',[contour(d,u,t)for u in spans(-1,1,12,4)],.014)
        if dmc and d<0:
            for t in np.linspace(.075,.91,7):
                x,y,z=contour(d,0,t)
                box('black',0,y+.023,z,1.57-.36*t,.033,.134)
    if not opened:
        def roof(u,t):
            return (1-t)*contour(1,u,1)+t*contour(-1,u,1)+[0,.029*sin(t*pi),0]
        patch('roof',spans(-1,1,12,4),spans(0,1,8,3),roof,(0,1,0),lambda u,t:(t,.5+.498*u))
        for d in [-1,1]:
            def frame(a,t):
                x=(1-a)*contour(1,d,t)+a*contour(-1,d,t)
                x[0]=d*(width(x[2],belt(x[2]))-t*(.093 if van else .149))
                x[1]=(1-t)*belt(x[2])+t*(top-.071)+.029*t*sin(a*pi)
                return x
            for a,b,n in [(0,.05,'roof'),(.05,.86 if not van else .935,'sideL' if d==1 else 'sideR'),(.86 if not van else .935,1,'roof')]:
                patch(n,spans(a,b,9 if b-a>.5 else 2,4 if b-a>.5 else 1),spans(0,1,5,2),frame,[d,0,0],lambda u,t:((u-a)/(b-a) if d==1 else (b-u)/(b-a),1-t))
            for a in ([.38,.66] if van else [.51] if sedan else [.71]):
                strip('chrome' if fin else 'black',[frame(a,t)for t in spans(0,1,6,1)],.027,(1,0,0))
            if not far:
                for t in [0,1]:strip('chrome',[frame(u,t)for u in np.linspace(0,1,15)],.011)
                if dmc:strip('black',[frame(u,.35)for u in np.linspace(.13,.67,8)],.014)
                if van:
                    for a in np.linspace(.86,.989,5):strip('black',[frame(a,t)for t in np.linspace(.09,.896,5)],.016,(1,0,0))
    else:
        box('black',0,.522,(B+C)/2,1.46,.079,C-B)
        for d in [-1,1]:
            box('extraR',d*.688,.738,(B+C)/2,.159,.431,C-B)
            for z in [B+.883,C-.226]:
                box('extraR',d*.323,.668,z-.176,.554,.147,.396)
                box('extraR',d*.323,.871,z,.575,.529,.104)
                if not far:box('extraR',d*.323,1.146,z,.253,.112,.086)
        box('extraL',0,.87,B+.125,1.36,.198,.186)
        box('extraR',0,.997,C-.017,1.425,.135,.254)
        for d in [-1,1]:
            patch('extraR',spans(B,C,15,5),S,lambda s,t:(d*(.612*(1-t)+width(s,belt(s))*t),belt(s)+.009,s),[0,1,0],lambda s,t:((s-B)/(C-B),t))
            strip('chrome',[(d*width(s,belt(s)),belt(s)+.016,s)for s in spans(B,C,18,4)],.013)
        if not far:
            strip('black',[(.373+.163*cos(t),.972+.15*sin(t),B+.386+.055*sin(t))for t in np.linspace(0,2*pi,25)],.015,(0,0,1))
            if six:
                for d in (-1,1):
                    for s in np.linspace(2.46,3.35,11):box('chrome',d*(width(s,.705)+.004),.698,s,.031,.193,.02)
                    for h in [.46,.541,.632]:strip('chrome',[(d*(width(s,h)+.012),h,s)for s in np.linspace(2.38,5.126,16)],.014)
    if not far:
        box('black',0,.195,L-.545,.397,.086,.794)
        for d in [-1,1]:
            box('chrome',d*.466,.219,L-.167,.098,.087,.254)
            for z in ax:
                box('black',d*(T-.391),r,z,.246,.152,.156)
    for i,a in enumerate(ax):
        for d in (-1,1):
            obj=('tire1Shape' if d==1 else 'tire2Shape') if i==0 else 'tire'+str(i+2)+'Shape'
            radial=spans(0,2*pi,24 if not six else 20,12)
            track=width(a,.485)-.115
            def turns(u,t,s):return (d*(track+s),r+r*t*sin(u),a+r*t*cos(u))
            profile=[(0,.115),(.29,.104),(.51,.078),(.59,.108),(.67,.111),(.83,.109),(.944,.10),(1,.079)] if not far else [(0,.105),(.75,.107),(1,.079)]
            patch('hub' if van or fin else 'alloy',radial,range(len(profile)),lambda u,t:turns(u,*profile[t]),[d,0,0],lambda u,t:(.5+.497*d*profile[t][0]*cos(u),.5-.497*profile[t][0]*sin(u)))
            patch('tread',radial,S,lambda u,t:turns(u,1,.079-.174*t),lambda x:(x-[0,r,a])*[0,1,1],lambda u,t:(t,u/(2*pi)))
            patch('black',radial,S,lambda u,t:turns(u,t,-.095),[-d,0,0],lambda u,t:(.5+t*.48*cos(u),.5+t*.48*sin(u)))
    return out

def construct(k, v, level):
    from refit import refit
    return refit(k, level, base_shape(k, v, level))
