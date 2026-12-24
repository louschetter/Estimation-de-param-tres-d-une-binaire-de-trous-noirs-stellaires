import numpy as np
import numpy.random as rd
import matplotlib.pyplot as plt
import h5py
from gwpy.timeseries import TimeSeries
from scipy import signal
from scipy.signal.windows import tukey
from pycbc.waveform import get_td_waveform
from pycbc.detector import Detector
from tqdm import tqdm


# ---------------------- IMPORTATION, PRÉPARATION ET VISUALISATION DES DONNÉES ---------------------- #

# Importation des données
fn_h1 = "H-H1_LOSC_4_V1-1126256640-4096.hdf5"
fn_l1 = "L-L1_LOSC_4_V1-1126256640-4096.hdf5"

with h5py.File(fn_h1, "r") as f:
    strainH1 = f["strain"]["Strain"][:]
    dtH1 = f["strain"]["Strain"].attrs["Xspacing"]
    t0H1 = f["strain"]["Strain"].attrs["Xstart"]

with h5py.File(fn_l1, "r") as f:
    strainL1 = f["strain"]["Strain"][:]
    dtL1 = f["strain"]["Strain"].attrs["Xspacing"]
    t0L1 = f["strain"]["Strain"].attrs["Xstart"]

delta_t = dtL1 # pas d'échantillonnage
t_event = 1126259462.4


# On s'intéresse uniquement à l'intervalle de 32s autour de l'événement
t_start = t_event - 16
t_end = t_event + 16

t_H1 = t0H1 + np.arange(len(strainH1)) * dtH1
indH1 = (t_H1 >= t_start) & (t_H1 < t_end)
strainH1 = strainH1[indH1]
t_H1_1 = t_H1[indH1]

t_L1 = t0L1 + np.arange(len(strainL1)) * dtL1
indL1 = (t_L1 >= t_start) & (t_L1 < t_end)
strainL1 = strainL1[indL1]
t_L1_1 = t_L1[indL1]

# Données brutes autour de l'événement :
plt.figure(figsize=(12, 5))
plt.plot(t_H1_1 - t_event, strainH1)
plt.title("Signal non blanchi H1 - Hanford (GW150914)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(t_L1_1 - t_event, strainL1)
plt.title("Signal non blanchi L1 - Livingston (GW150914)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()


# Signaux blanchis et passe-bandés

def signal_blanch(pts, dt, psd0=None):
    '''
    Fonction qui prend en argument un signal avec des données réelles, avec l'intervalle dt entre chaque point,
    et qui renvoie le signal blanchi.
    '''
    pts = pts - np.mean(pts)
    nbr_pt = len(pts)
    frq = np.fft.rfftfreq(nbr_pt, dt) #tab des frq positives
    pts_frq = np.fft.rfft(pts * tukey(nbr_pt, 0.1))
    if psd0 is None :
        frq_psd , psd = signal.welch(pts, fs=1/dt, window="hann", nperseg=int(4 / dt), noverlap=None,
            nfft=None, detrend="constant", return_onesided=True, scaling="density", axis=-1, average="mean")
        psd_interp = np.interp(frq, frq_psd, psd) #estimation (par aj linéaire) de la psd pour les frq voulues
    else :
        psd_interp = psd0
    pts_frq_bl = pts_frq / np.sqrt(psd_interp / (2 * dt))
    return np.fft.irfft(pts_frq_bl, nbr_pt)


strainH1_bl = signal_blanch(strainH1, dtH1)
strainL1_bl = signal_blanch(strainL1, dtL1)

strainH1_pb = TimeSeries(strainH1_bl, t0=t_H1_1[0], dt=dtH1).bandpass(30, 400)
strainL1_pb = TimeSeries(strainL1_bl, t0=t_L1_1[0], dt=dtL1).bandpass(30, 400)

plt.figure(figsize=(12, 5))
plt.plot(t_H1_1 - t_event, strainH1_pb)
plt.title("Signal H1 blanchi et passe-bandé - Hanford (GW150914)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(t_L1_1 - t_event, strainL1_pb)
plt.title("Signal L1 blanchi et passe-bandé - Livingston (GW150914)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()


# Zoom autour de l'événement :
indH1_2 = (t_H1_1 >= t_event - 0.2) & (t_H1_1 < t_event + 0.2)
strainH1_pb2 = strainH1_pb[indH1_2]
t_H1_2 = t_H1_1[indH1_2]

indL1_2 = (t_L1_1 >= t_event - 0.2) & (t_L1_1 < t_event + 0.2)
strainL1_pb2 = strainL1_pb[indL1_2]
t_L1_2 = t_L1_1[indL1_2]

plt.figure(figsize=(12, 5))
plt.plot(t_H1_2 - t_event, strainH1_pb2)
plt.title("Signal H1 blanchi et passe-bandé - Hanford (GW150914) - (zoom)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(t_L1_2 - t_event, strainL1_pb2)
plt.title("Signal L1 blanchi et passe-bandé - Livingston (GW150914)- (zoom)")
plt.xlabel("Temps - t_event (s)")
plt.ylabel("Strain")
plt.show()


# Calcul de la densité spectrale de la puissance du bruit (PSD) de chaque signal :
freq_psdH1, psdH1 = signal.welch(strainH1, fs=1/dtH1, window="hann", nperseg=int(4 / dtH1), noverlap=None,
    nfft=None, detrend="constant", return_onesided=True, scaling="density", axis=-1, average="mean")

freq_psdL1, psdL1 = signal.welch(strainL1, fs=1/dtL1, window="hann", nperseg=int(4 / dtL1), noverlap=None,
    nfft=None, detrend="constant", return_onesided=True, scaling="density", axis=-1, average="mean")

# Densité spectrale :
plt.figure(figsize=(10, 5))
plt.loglog(freq_psdH1, psdH1, label="H1 (Hanford)")
plt.loglog(freq_psdL1, psdL1, label="L1 (Livingston)")
plt.xlabel("Fréquence (Hz)")
plt.ylabel("PSD (s)")
plt.title("Densité spectrale de la puissance du bruit (PSD)")
plt.xlim(10, 2000)
plt.legend()
plt.show()

# on définit la fréquence de coupure (à laquelle on détecte le signal qui nous intéresse)
f_min = 30



# ---------------------- GENERATION D'UN SIGNAL ---------------------- #

# valeurs fixées issues de l'estimation de GW150914
right_ascension = 1.95
declination = -1.27
polarization = 0.82

def alignement(don_reel, don_gen, t0, dt):
    '''
    Cette fonction va aligner le signal généré pour qu'il corresponde aux mêmes fréquences que le signal réel, 
    et elle renvoie les données dans le domaine fréquentiel.
    '''
    tab = np.zeros(len(don_reel))
    tab_don_gen = don_gen.numpy()
    ind_i = int(round((float(don_gen.start_time) - t0) / dt))
    ind_f = ind_i + len(tab_don_gen)
    tab[ind_i: ind_f] = tab_don_gen
    return np.fft.rfft(tab)*dt

# Calcul de la transformée de Fourier des données réelles et de la PSD sur ces mêmes fréquences
strainH1_f = np.fft.rfft(strainH1) * dtH1
strainL1_f = np.fft.rfft(strainL1) * dtL1
freqH1 = np.fft.rfftfreq(len(strainH1), dtH1)
freqL1 = np.fft.rfftfreq(len(strainL1), dtL1)
dfH1 = freqH1[1] - freqH1[0]
dfL1 = freqL1[1] - freqL1[0]
psdH1 = np.interp(freqH1, freq_psdH1, psdH1)
psdL1 = np.interp(freqL1, freq_psdL1, psdL1)


def gen_signal(tab_para):
    '''
    Ordre des paramètres est : mass1, mass2, spin1, spin2, inclinaison, coa_phase, A, alpha, dt
    '''
    mass1 = tab_para[0]
    mass2 = tab_para[1]
    spin1z = tab_para[2]
    spin2z = tab_para[3]
    inclination = tab_para[4]
    coa_phase = tab_para[5]
    A = tab_para[6]
    alpha = tab_para[7]
    dt = tab_para[8] #décalage temporel pour faire coïncider exactement avec t_event

    apx = "IMRPhenomD" #modèle phénoménologique, avec : PHASE 1 - ils se tournent autour (inspiral), PHASE 2 - "collision" (fusion), PHASE 3 - le "après" (ringdown)
    det_h1 = Detector("H1") 
    det_l1 = Detector("L1")
    #pycbc connait les coordonnées géographiques et l'orientation exacte de chaque détecteur

    # on génère deux polarisations sans bruit (dans le domaine temporel)
    hp, hc = get_td_waveform(
        approximant=apx, #modèle utilisé
        mass1=mass1, #masse astre 1 en masse solaire
        mass2=mass2, #masse astre 2 en masse solaire
        spin1z=spin1z, #spin astre 1
        spin2z=spin2z, #spin astre 2
        inclination=inclination, # angle d'inclinaison du plan orbital par rapport à la ligne de visée
        coa_phase=coa_phase, #phase orbitale au moment de la coalescence
        delta_t=delta_t, # intervalle d'échantillonnage
        f_lower=f_min, #fréquence de coupure
        distance=410
        )

    # on met l'événement à t = t_event au lieu de t=0
    hp.start_time += t_event
    hc.start_time += t_event

    # projection sur chaque détecteur
    signal_h1 = det_h1.project_wave(hp, hc, right_ascension, declination, polarization)
    signal_l1 = det_l1.project_wave(hp, hc, right_ascension, declination, polarization)

    # alignement sur les données réelles et passage dans l'espace de Fourier
    h1_f = alignement(strainH1, signal_h1, t0=t_H1_1[0], dt=dtH1)
    l1_f = alignement(strainL1, signal_l1, t0=t_L1_1[0], dt=dtL1)

    # formule pour trouver h_temps en fréquence : A * exp(i*alpha) * exp(-2i*pi*f*dt) * h(f)
    h1_temp_f = A * np.exp(1j * alpha) * np.exp(-2j * np.pi * freqH1 * dt) * h1_f
    l1_temp_f = A * np.exp(1j * alpha) * np.exp(-2j * np.pi * freqL1 * dt) * l1_f

    return h1_temp_f, l1_temp_f


# ---------------------- EXECUTION DU MCMC ---------------------- #


def ps(h_f, g_f, psd, freq, df, fmin=30):
    '''
    Fonction qui prend en argument h_f, g_f signaux dans le domaine fréquentiel,
    et renvoie un produit scalaire.
    On définit une fréquence min pour ne pas diviser par 0 dans la suite.
    '''
    indnul = freq >= fmin
    return 4*np.real(  np.sum( (h_f[indnul]*np.conjugate(g_f[indnul])/psd[indnul])*df  ))


def log_likelihood(para):
    nH1_f, nL1_f = gen_signal(para)
    return -1/2 * (ps(strainH1_f - nH1_f, strainH1_f - nH1_f, psdH1, freqH1, dfH1) + ps(strainL1_f - nL1_f, strainL1_f - nL1_f, psdL1, freqL1, dfL1) )


def log_prior(para_test):
    '''
    Ordre des paramètres : mass1, mass2, spin1, spin2, inclinaison, coa_phase, A, alpha, dt
    '''
    dim = len(para_test)
    para_min = np.array([5, 5, -1, -1, 0, 0, 0, 0, -1])
    para_max = np.array([130, 130, 1, 1, np.pi, 2*np.pi, 2, 2*np.pi, 1])
    res0 = []
    for i in range(0, dim):
        if (para_test[i] >= para_min[i]) and (para_test[i] <= para_max[i]) :
            res0.append(1)
        else :
            res0.append(0)
    if para_test[1] > para_test[0] :
        res0.append(0)
    res1 = np.prod(res0)
    if res1 == 1 :
        return 0
    else :
        return -np.inf


def algo(tab_para, list_sigma0, N):
    '''
    Ordre des paramètres est : mass1, mass2, spin1, spin2, inclinaison, coa_phase, A, alpha, dt
    Implémente MCMC (Metropolis-Hastings), et renvoie le dernier jeu de paramètres
    '''   
    tabh = [ tab_para ]
    for i in tqdm(range(1, N+1)):
        ind = rd.randint(len(list_sigma0), size=len(tab_para))
        sigmas = list_sigma0[ind, np.arange(len(tab_para))]
        nvx_h = rd.normal(tabh[-1], sigmas) # nouveaux paramètres 
        if log_prior(nvx_h) == -np.inf :
            tabh.append(tabh[-1])
        else :
            alpha = log_likelihood(nvx_h) - log_likelihood(tabh[-1])
            u = rd.uniform(0, 1)
            if np.log(u) < alpha:
                tabh.append(nvx_h)
            else:
                tabh.append(tabh[-1])
    return np.array(tabh[-1])

# on cherche les meilleurs paramètres :

#Exemple de paramètres qu'on prend comme paramètres de base:
mass1_0 = 35 #masse astre 1 en masse solaire
mass2_0 = 25 #masse astre 2 en masse solaire
spin1z_0 = 0 #spin astre 1
spin2z_0 = 0 #spin astre 2
inclination_0 = 1.23 # angle d'inclinaison du plan orbital par rapport a la ligne de visée
coa_phase_0 = 0 #phase orbitale au moment de la coalescence
A_0 = 1 # amplitude du signal
alpha_0 = np.pi 
dt_0 = 0.01

para1 = np.array([mass1_0, mass2_0, spin1z_0, spin2z_0, inclination_0, coa_phase_0, A_0, alpha_0, dt_0])
liste_sigma_0 = np.array([ [0.5, 0.5, 0.02, 0.02, 0.03, 0.05, 0.02, 0.05, 0.0005],
    [2.0, 2.0, 0.10, 0.10, 0.15, 0.30, 0.10, 0.30, 0.0020],
    [10., 10., 0.30, 0.30, 0.50, 1.00, 0.30, 1.00, 0.0100] ])


res0 = algo(para1, liste_sigma_0, 2000)

# visualisation de l'onde générée avec les meilleurs paramètres avec les données réelles
signal_h1_f1, signal_l1_f1 = gen_signal(res0)

signal_h1_t1 = np.fft.irfft(signal_h1_f1, n=len(strainH1)) / dtH1
signal_l1_t1 = np.fft.irfft(signal_l1_f1, n=len(strainL1)) / dtL1

h1_bl = signal_blanch(signal_h1_t1, dtH1, psd0=psdH1)
l1_bl = signal_blanch(signal_l1_t1, dtL1, psd0=psdL1)

h1_pb = TimeSeries(h1_bl, t0=t_H1_1[0], dt=dtH1).bandpass(30, 400)
l1_pb = TimeSeries(l1_bl, t0=t_L1_1[0], dt=dtL1).bandpass(30, 400)

plt.figure(figsize=(12, 5))
plt.plot(t_H1_1 - t_event, strainH1_pb, color="lightgrey", label="Données H1")
plt.plot(t_H1_1 - t_event, h1_pb, label="Modèle H1")
plt.ylabel("Strain")
plt.xlabel("Temps - t_event (s)")
plt.xlim(-0.2, 0.1)
plt.legend()
plt.savefig('fig_genH1')
plt.show()

plt.figure(figsize=(12, 5))
plt.plot(t_L1_1 - t_event, strainL1_pb, color="lightgrey", label="Données L1")
plt.plot(t_L1_1 - t_event, l1_pb, label="Modèle L1")
plt.ylabel("Strain")
plt.xlabel("Temps - t_event (s)")
plt.xlim(-0.2, 0.1)
plt.legend()
plt.savefig('fig_genL1')
plt.show()

print(res0)