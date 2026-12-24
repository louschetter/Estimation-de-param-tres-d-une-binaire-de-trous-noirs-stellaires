import numpy as np
import numpy.random as rd
import matplotlib.pyplot as plt
import random
from timeit import default_timer as time


def gaus1(x, sigmaf=1, mu=0):
    '''
    Gaussienne d'écart-type sigma et centrée en mu
    '''
    return np.exp(-((x-mu)**2)/(2*sigmaf**2))/np.sqrt(2*np.pi*sigmaf**2)

def gaus2(x, sigmaf=1, mu=5):
    '''
    Gaussienne double avec l'une centrée en -mu d'écart-type sigmaf et l'autre centrée en mu d'écart-type sigmaf
    '''
    mu1 = -mu
    mu2 = mu
    return np.exp(-((x-mu1)**2)/(2*sigmaf**2))/np.sqrt(2*np.pi*sigmaf**2) + np.exp(-((x-mu2)**2)/(2*sigmaf**2))/np.sqrt(2*np.pi*sigmaf**2)


#Algo
def algo(x0, sigma0, fonction, sigmaf, muf, N):
    '''
    Algorithme Metropolis-Hastings avec un unique sigma (écart-type de la loi normale utilisée pour choisir les points suivants)
    '''
    tab = [x0]
    for i in range(1, N+1):
        x = rd.normal(tab[-1], sigma0)
        alpha = fonction(x, sigmaf, muf)/fonction(tab[-1], sigmaf, muf)
        u = rd.uniform(0, 1)
        if u < alpha:
            tab.append(x)
        else:
            tab.append(tab[-1])
    return np.array(tab)


def algo_listesigma(x0, listesigma0, fonction, sigmaf, muf, N):
    '''
    Algorithme Metropolis-Hastings avec plusieurs sigmas (choisis aléatoirement parmi ceux de la liste listesigma0 pour chaque nouveau point).
    Intérêt : mélanger un choix du point suivant proche (avec précision), et d'un choix de point suivant loin pour changer de gaussienne
    '''
    tab = [x0]
    for i in range(1, N+1):
        x = rd.normal(tab[-1], random.choice(listesigma0))
        alpha = fonction(x, sigmaf, muf)/fonction(tab[-1], sigmaf, muf)
        u = rd.uniform(0, 1)
        if u < alpha:
            tab.append(x)
        else:
            tab.append(tab[-1])
    return np.array(tab)


def algo_dexplo(x0, sigma0, fonction, sigmaf, muf, d, N):
    '''
    Algorithme Metropolis-Hastings avec un sigma, et avec plusieurs explorateurs (d explorateurs).
    Intérêt : paralléliser les calculs, pour diminuer le temps d'exécution
    '''
    tab = np.zeros((N+1,d))
    tab[0] = x0
    for i in range(1, N+1):
        x = rd.normal(tab[i-1, :], sigma0)
        alpha = fonction(x, sigmaf, muf)/fonction(tab[i-1,:], sigmaf, muf)
        u = rd.uniform(0, 1, size=d)
        resa = (u < alpha).astype(int)*x
        resb = (u >= alpha).astype(int)*tab[i-1]
        tab[i] = resa + resb
    return np.reshape(tab, d*(N+1))


# ----- Gaussienne simple, un seul sigma et un seul explorateur ----- #
fig1, axes1 = plt.subplots(1, 2, figsize=(14, 6))
fig1.suptitle(r"Algorithme MH - Gaussiennes simples, un unique $\sigma_0$, un seul explorateur", fontsize=14)

axes1[0].set_title('Différents écarts-types pour la distribution cible')
axes1[0].hist(algo(0, 1, gaus1, 1, 0, 100000), bins=200, density=True,histtype='step', label=r"$\sigma_f$ = 1")
axes1[0].hist(algo(0, 1, gaus1, 8, 0, 100000), bins=200, density=True,histtype='step', label=r"$\sigma_f$ = 8")
axes1[0].hist(algo(0, 1, gaus1, 17, 0, 100000), bins=200, density=True,histtype='step', label=r"$\sigma_f$ = 17")
axes1[0].legend()
#On a des gaussiennes bien formées qui correspondent à la distribution cible, donc toute la gaussienne est bien explorée peu importe le choix de sigma_f

axes1[1].set_title('Différents écarts-types pour le choix des points suivants')
axes1[1].hist(algo(0, 1, gaus1, 1, 0, 100000), bins=200, density=True, histtype='step', label=r"$\sigma_0$ = 1")
axes1[1].hist(algo(0, 200, gaus1, 1, 0, 100000), bins=200, density=True,histtype='step', label=r"$\sigma_0$ = 200")
axes1[1].hist(algo(0, 1000, gaus1, 1, 0, 100000), bins=200, density=True,histtype='step', label=r"$\sigma_0$ = 1000")
axes1[1].legend()
#En augmentant sigma_0, on a plus de points de 'pics', ce qui signifie que la gaussienne est difficilement parcourue, l'explorateur a tendance à rester au même endroit car les points suivants sont souvent rejetés

plt.tight_layout()
fig1.savefig("fig_gaus_simple.png")
plt.show()


### ----- Gaussienne double, un seul sigma, un seul explorateur -----

fig3, axes3 = plt.subplots(2, 3, figsize=(14, 6))
fig3.suptitle(r"Algorithme MH - Gaussienne double, un unique $\sigma_0$, un seul explorateur", fontsize=14)

axes3[0, 0].set_title(r'$\sigma_0$ = 0.2')
for i in range(1, 20) : 
    axes3[0, 0].hist(algo(10, 0.2, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[0, 0].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont très rarement toutes les deux parcourues


axes3[0, 1].set_title(r'$\sigma_0$ = 1')
for i in range(1, 20) : 
    axes3[0, 1].hist(algo(10, 1, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[0, 1].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont rarement toutes les deux parcourues


axes3[0, 2].set_title(r'$\sigma_0$ = 5')
for i in range(1, 20) : 
    axes3[0, 2].hist(algo(10, 5, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[0, 2].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont parfois toutes les deux parcourues, mais pas forcément à temps égaux (peu de passages de l'une à l'autre)


axes3[1, 0].set_title(r'$\sigma_0$ = 20')
for i in range(1, 20) : 
    axes3[1, 0].hist(algo(10, 20, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[1, 0].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont souvent toutes les deux parcourues et souvent à temps égaux (plusieurs passages de l'une à l'autre)


axes3[1, 1].set_title(r'$\sigma_0$ = 50')
for i in range(1, 20) : 
    axes3[1, 1].hist(algo(10, 50, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[1, 1].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont très souvent toutes les deux parcourues et souvent à temps égaux (beaucoup de passages de l'une à l'autre), mais avec plusieurs points de stagnation


axes3[1, 2].set_title(r'$\sigma_0$ = 110')
for i in range(1, 20) : 
    axes3[1, 2].hist(algo(10, 110, gaus2, 7, 20, 100000), bins=200, density=True, histtype='step')
axes3[1, 2].set_xlim(-40, 40)
# Commentaire : Les gaussiennes sont très souvent toutes les deux parcourues et souvent à temps égaux (beaucoup de passages de l'une à l'autre), mais beaucoup de points de stagnation

plt.tight_layout()
fig3.savefig("fig_gaus_doubles_1sigma.png")
plt.show()

# Commentaire : pour pouvoir exploiter toute la distribution, il faut un compromis entre choisir un trop petit ou un trop grand sigma0 :
# sigma_0 trop petit, on ne pourra pas exploiter toute la distribution car l'explorateur se retrouvera "piégé"
# sigma_0 trop grand, les points suivants sont trop éloignés donc trop souvent rejetés, donc l'explorateur stagne au même endroit


### Gaussienne double avec une liste de sigma0
fig4, axes4 = plt.subplots(1, 3, figsize=(14, 4))
fig4.suptitle(r"Algorithme MH - Gaussienne double, une liste de $\sigma_0$, un seul explorateur", fontsize=14)

axes4[0].set_title(r'$\sigma_{distribution}$ = 0.5 - $\sigma_0$ = [0.2, 3, 7, 10, 20]')
for i in range(1, 20) : 
    axes4[0].hist(algo_listesigma(30, [0.2, 3, 7, 10, 20], gaus2, 0.5, 30, 100000), bins=200, density=True, histtype='step')
axes4[0].set_xlim(-50, 50)

axes4[1].set_title(r'$\sigma_{distribution}$ = 3 - $\sigma_0$ = [0.2, 3, 7, 10, 20]')
for i in range(1, 20) : 
    axes4[1].hist(algo_listesigma(30, [0.2, 3, 7, 10, 20], gaus2, 3, 30, 100000), bins=200, density=True, histtype='step')
axes4[1].set_xlim(-50, 50)

axes4[2].set_title(r'$\sigma_{distribution}$ = 7 - $\sigma_0$ = [0.2, 3, 7, 10, 20]')
for i in range(1, 20) : 
    axes4[2].hist(algo_listesigma(30, [0.2, 3, 7, 10, 20], gaus2, 7, 30, 100000), bins=200, density=True, histtype='step')
axes4[2].set_xlim(-50, 50)


plt.tight_layout()
fig4.savefig("fig_gaus_doubles_listesigma.png")

plt.show()

# Commentaire : avec une liste de sigma_0 au lieu d'un seul, et en connaissant l'ordre de grandeur des paramètres de la distribution, on est sûr d'explorer toute la distribution sans avoir trop de points de stagnation.


#Gaussienne simple avec plusieurs explorateurs

start1 = time()
algo(0, 1, gaus1, 1, 0, 100000)
end1 = time()
timesspend1 = end1 - start1

start1b = time()
algo_dexplo(0, 1, gaus1, 1, 0, 2, 50000)
end1b = time()
timesspend1b = end1b - start1b

start2 = time()
algo_dexplo(0, 1, gaus1, 1, 0, 10, 10000)
end2 = time()
timesspend2 = end2 - start2

start3 = time()
algo_dexplo(0, 1, gaus1, 1, 0, 100, 1000)
end3 = time()
timesspend3 = end3 - start3

start4 = time()
algo_dexplo(0, 1, gaus1, 1, 0, 1000, 100)
end4 = time()
timesspend4 = end4 - start4

print(f"On compare la vitesse d'exécution en augmentant le nombre d'explorateurs, avec le même nombre total de points explorés :\n- pour 1 explorateur : {timesspend1}\n- pour 2 explorateurs : {timesspend1b}\n- pour 10 explorateurs : {timesspend2}\n- pour 100 explorateurs : {timesspend3}\n- pour 1000 explorateurs : {timesspend4}\n")
