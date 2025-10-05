#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Jul 31 18:21:01 2020

@author: andremounier
"""

# In[1] Importation des modules

PrtLevel=1 # print level, more print for large values of PrtLevel

import numpy as np
from scipy.integrate import quad, simps

# In[2] Importation des constantes
# import IniTP1Constants

#Constantes physiques
fichier_CSTE = open("Constantes.txt","r").read().split('\n\n')
Constantes = {}
for elem in fichier_CSTE:
	entrée = elem.split(',')
	Constantes[entrée[0]] = [float(entrée[i]) for i in range(1,len(entrée))]

#Données atmosphériques
fichier_ATM = open("Donnees_Atmosphere.txt","r").read().split('\n\n')
Données_Atmosphère = {}
for elem in fichier_ATM:
	entrée = elem.split(',')
	Données_Atmosphère[entrée[0]] = [float(entrée[i]) for i in range(1,len(entrée))]

#Données liées au CO2
fichier_CO2 = open("Donnees_CO2.txt","r").read().split('\n\n')
Données_CO2 = {}
for elem in fichier_CO2:
	entrée = elem.split(',')
	Données_CO2[entrée[0]] = [float(entrée[i]) for i in range(1,len(entrée))]

#Données liées à la vapeur d'eau
fichier_H2O = open("Donnees_H2O.txt","r").read().split('\n\n')
Données_H2O = {}
for elem in fichier_H2O:
	entrée = elem.split(',')
	Données_H2O[entrée[0]] = [float(entrée[i]) for i in range(1,len(entrée))]


# In[3] Définition des constantes

hPlanck			= Constantes['Constante de Planck'][0]
cLight			= Constantes['Vitesse de la lumiere dans le vide'][0]
kB			= Constantes['Constante de Boltzmann'][0]
P_standard 	= Constantes['Pression standard'][0]
T_standard 	= Constantes['Temperature standard'][0]
Na			= Constantes["Constante d'Avogadro"][0]
R			= Constantes['Constante des gaz pafaits'][0]
sigma_SB		= Constantes['Constante de Stefan-Boltzmann'][0]

Coeffs_température 	= Données_Atmosphère['Evolution de la temperature']
Z_T					= Données_Atmosphère['Altitude de la tropopause'][0]
h_r					= Données_Atmosphère['Hauteur caracteristique en pression'][0]
dTdz_REF				= Données_Atmosphère['Gradient thermique de reference'][0]
#dTdz_REF = dTdz_REF*1.e-3 # convert in K/m

nu_coupure_CO2		= Données_CO2["Nombres d'onde a coupure"]
pente_AT_CO2			= Données_CO2['Pentes de la section efficace']
intersection_AT_CO2 	= Données_CO2["Ordonnees a l'origine de la section efficace"]

h_e_REF 			= Données_H2O["Hauteur caracteristique de la vapeur d'eau"][0]
x0_H2O_REF		= Données_H2O["Fraction molaire standard en vapeur d'eau"][0]
coupure			= Données_H2O["Nombre d'onde de coupure"][0]
Coeffs_avant 	= Données_H2O['Coefficients avant coupure']
Coeffs_après 	= Données_H2O['Coefficients apres coupure']
Coeffs_CYES 		= Données_H2O['Coefficients du Continuum']
M_mol_H2O        = Données_H2O['Masse molaire'][0] # kg/mole
# temporaire
n0_H2O_REF = x0_H2O_REF*P_standard/R/T_standard*Na # fraction molaire de H2O a la surface pour le profile de reference
m_H2O_REF  = M_mol_H2O*n0_H2O_REF*h_e_REF*1e3/Na*(1-np.exp(-Z_T/h_e_REF)) # Masse totale de H2O pour le profile de reference
if PrtLevel >=3:
        print('n0_H2O_REF :',n0_H2O_REF,'  m_H2O_REF:',m_H2O_REF,'  h_e_REF:',h_e_REF)

# In[4] Fonctions préliminaires

def Température_REF(z):
	"""
	Profil vertical de température de référence 
	
	 - Entrée(s) : Altitude (en km)
	 - Sortie(s) : Température (en K)
	"""
	res = 0
	for i in range(len(Coeffs_température)):
		res+= Coeffs_température[i]*z**i
	return res

def AtmTemp(z, Tas = 294, dTdz = dTdz_REF, AdjustTRef = False):
        """	Profil vertical de température; profil linéaire en fnction de l'altitude z
	
	 - Entrée(s) : Altitude (en km), Température en bas de l'atmoshère (en K), Gradient thermique (en K/km)
                       AdjustTRef (logical): if true, temperature is adjsuted respective to the reference temp profile
	 - Sortie(s) : Température (en K)
        """
        # dTdz = dTdz*1.e3 # convert in K/km
        if AdjustTRef:
                return Température_REF(z)+(Tas-294)+(dTdz-dTdz_REF)*z
        else:
                return Tas+dTdz*z

def Température_ajustée(z, Tas = 294, dTdz = dTdz_REF):
	"""
	Température selon l'altitude
	
	 - Entrée(s) : Altitude (en km), Température en bas de l'atmoshère (en K), Gradient thermique (en K/km)
	 - Sortie(s) : Température (en K)
	"""
	return Température_REF(z)+(Tas-294)+(dTdz-dTdz_REF)*z

def BPlanck(nu,T):
    """
	Loi de Planck
	
	 - Entrée(s) : Nombre d'onde (en cm-1) et Température
	 - Sortie(s) : Spectre de luminance (en W/m2.cm-1)
	"""
    nu = 1e2*nu #passage en m-1
    return 1e2*2*np.pi*hPlanck*nu**3*cLight**2/(np.exp(cLight*hPlanck*nu/kB/T)-1)

def Stefan_Boltzmann(T):
	"""
	Loi de Stefan-Boltzmann
		
	 - Entrée(s) : Température
	 - Sortie(s) : Flux (en W/m2)
	"""
	return sigma_SB*T**4


# In[5] Fonctions de modélisation des sections efficaces

def EffSect_CO2(nu):
	"""
	Calcul de la section efficace du CO2, après tri 
	
	 - Entrée(s) : Nombre d'onde (en cm-1)
	 - Sortie(s) : Section efficace (en m2/molécule)
	"""
	compteur = 0
	while nu > nu_coupure_CO2[compteur+1]:
		compteur+=1
	return np.exp(pente_AT_CO2[compteur]*nu+intersection_AT_CO2[compteur])

def EffSect_H2O(nu):
	"""
	Calcul de la section efficace de la vapeur d'eau
	
	 - Entrée(s) : Nombre d'onde (en cm-1)
	 - Sortie(s) : Section efficace (en m2/molécule)
	"""
	res = 0
	if nu < coupure:
		for i in range(len(Coeffs_avant)):
			res+=Coeffs_avant[i]*nu**i
		return np.exp(res)
	else : 
		for i in range(len(Coeffs_après)):
			res+=Coeffs_après[i]*nu**i
	return np.exp(res)

def Continuum(nu):
        """
	Prise en compte du continuum
	
	 - Entrée(s) : Nombre d'onde (en cm-1)
	 - Sortie(s) : Section efficace (en m2/(molecule**2)
        !!!! JLD a revoir !!!!
        """
        res = 0
        for i in range(len(Coeffs_CYES)):
                res+=Coeffs_CYES[i]*nu**i
        res = np.exp(res) / float(n0_H2O_REF)
        return res

# In[6] Fonctions de calcul des spectres de luminance

def F_surface_up_LW(Ts):
	"""
	Calcul de la luminance du rayonnement émis par la surface
	
	 - Entrée(s) : Température de surface (en K)
	 - Sortie(s) : Flux (en W/m2)
	"""
	return Stefan_Boltzmann(Ts)


def F_atmosphere_up_LW(X_CO2, m_H2O, Ts = 294, Tas = 294, dTdz = dTdz_REF, h_e = h_e_REF, nuRange = np.linspace(1,2500,100), CYES = True, AdjustTRef = False):
        """
	Compute the upward LW flux at the TOA and its spectrum
	
	 - Inputs : CO2 (en ppmv), total water vapour mass (kg/m2), surface temperature (K), air surface temperature (K), temperature vertical gradient (K/km), characteristic height of water vapour decrease (km), wave number range (cm-1), flag for WV continuum flag, flag to adjust temperature to reference profile
	 - Outputs : Radiatif flux at the TOA (W/m2), its spectrum (W/m2.cm), nuRange: wave number range (cm-1), spectrum of the flux emitted by the atmospher at the TOA (W/m2.cm)
        """
        # h_e = h_e*1.e3 # convert to km
        h_c = h_r/2
        h_x = h_r*h_e/(h_r+2*h_e)
        # number of molecules of CO2 / m3 of air at the surface (z=0)
        n0_CO2 = X_CO2*1e-6*P_standard*Na/R/T_standard
        # number of molecules of H2O / m3 of air at the surface (z=0)
        n0_H2O = m_H2O/M_mol_H2O*Na/(h_e*1.e3*(1.-np.exp(-Z_T/h_e)))
        # m_H2O_REF  = M_mol_H2O*n0_H2O_REF*h_e_REF*1e3/Na*(1-np.exp(-Z_T/h_e_REF)) # Masse totale de H2O pour le profile de reference
        if PrtLevel >=3: print('n0_H2O :',n0_H2O,'  m_H2O:',m_H2O)

        I_surf = np.zeros(len(nuRange))
        I_atm  = np.zeros(len(nuRange))

        for i,nu in enumerate(nuRange):
                N_CO2 = n0_CO2*h_c*1e3*EffSect_CO2(nu)
                if CYES:
                        N_H2O = n0_H2O*h_x*1e3*(EffSect_H2O(nu)+Continuum(nu)*n0_H2O)
                else:
                        N_H2O = n0_H2O*h_x*1e3*EffSect_H2O(nu)

                I_surf[i] = BPlanck(nu,Ts)*np.exp(-N_CO2*(1-np.exp(-Z_T/h_c))-N_H2O*(1-np.exp(-Z_T/h_x)))

                I_atm[i] = quad(lambda z: (N_CO2/h_c*np.exp(-z/h_c)+N_H2O/h_x*np.exp(-z/h_x))*BPlanck(nu,AtmTemp(z,Tas,dTdz,AdjustTRef=AdjustTRef))
                        *np.exp(N_CO2*(np.exp(-Z_T/h_c)-np.exp(-z/h_c)))
                        *np.exp(N_H2O*(np.exp(-Z_T/h_x)-np.exp(-z/h_x))),0,Z_T)[0]
        #
        I = I_surf+I_atm
        Flux = simps(I,nuRange)

        return Flux, I, nuRange, I_atm

def F_atmosphere_down_LW(X_CO2, m_H2O, Tas = 294, dTdz = dTdz_REF, h_e = h_e_REF, nuRange = np.linspace(1,2500,50), CYES = True, AdjustTRef = False):
        """
	Compute the downward LW flux toward the surface and its spectrum
	
	 - Inputs : CO2 (en ppmv), total water vapour mass (kg/m2), air surface temperature (K), temperature vertical gradient (K/km), characteristic height of water vapour decrease (km), wave number range (cm-1), flag for WV continuum flag, flag to adjust temperature to reference profile
	 - Outputs : downward radiatif flux at the surface (W/m2), its spectrum (W/m2.cm), nuRange: wave number range (cm-1), spectrum of the flux emitted by the atmospher toward the surface (W/m2.cm)
        """
        # h_e = h_e*1.e3 # convert to km
        h_c = h_r/2
        h_x = h_r*h_e/(h_r+2*h_e)

        n0_CO2 = X_CO2*1e-6*P_standard*Na/R/T_standard
        n0_H2O = m_H2O/M_mol_H2O*Na/(h_e*1.e3*(1.-np.exp(-Z_T/h_e)))

        I_atm = np.zeros(len(nuRange))

        for i,nu in enumerate(nuRange):
                N_CO2 = n0_CO2*h_c*1e3*EffSect_CO2(nu)
                if CYES:
                        N_H2O = n0_H2O*h_x*1e3*(EffSect_H2O(nu)+Continuum(nu)*n0_H2O)
                else : 
                        N_H2O = n0_H2O*h_x*1e3*EffSect_H2O(nu)
                étape1 = quad(lambda z: (N_CO2/h_c*np.exp(-z/h_c)+N_H2O/h_x*np.exp(-z/h_x))*BPlanck(nu,AtmTemp(z,Tas,dTdz,AdjustTRef=AdjustTRef))
                        *np.exp(N_CO2*(np.exp(-z/h_c)-1))
                        *np.exp(N_H2O*(np.exp(-z/h_x)-1)),0,0.5) 

                étape2 = quad(lambda z: (N_CO2/h_c*np.exp(-z/h_c)+N_H2O/h_x*np.exp(-z/h_x))*BPlanck(nu,AtmTemp(z,Tas,dTdz,AdjustTRef=AdjustTRef))
                        *np.exp(N_CO2*(np.exp(-z/h_c)-1))
                        *np.exp(N_H2O*(np.exp(-z/h_x)-1)),0.5,Z_T)

                I_atm[i] = étape1[0] + étape2[0]

        I = I_atm
        Flux = simps(I,nuRange)

        return Flux, I, nuRange, I_atm
