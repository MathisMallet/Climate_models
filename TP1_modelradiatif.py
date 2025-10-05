#!/usr/bin/env python
# coding: utf-8

# # TP1-1 : RADIATIVE MODEL OF THE EARTH ATMOSPHERE
# 
# Simple radiative transfer model for the Earth atmosphere based on the internships
# of André Mounier (2020) and Mathieu Maguet (2019).
# 
# Author: J-L Dufresne
# 
# ### Loading libraries

import numpy as np
import math as math
from math import exp
# Importe functions to compute the LW radiative flux 
# from TP1_LW import F_surface_up_LW, F_atmosphere_up_LW, F_atmosphere_down_LW
from TP1_LW import *
# ===============================
# Radiative Flux with H2O and CO2
# ===============================
# def LWRadFlux(Ts, Tas, dTdZ, XCO2, MH2O):
"""
  LW flux at the TOA and at the surface for an atmospheric profile. CO2 en H2O are the only two
  absorbing gas considered. 
  Input : Ts: surface temperature
          Tas : air temperature near the surface
          dTdZ : temperature verticale gradient (in K/m, usualy negative)
          XCO2 : CO2 concentration (ppmv)
          MH2O : H2O amount (in kg/m2, scalar or 1D array)
  Output: FupToa : Upward radiative Flux at the TOA (W/m2)
          FdnSrf : Downward radiative Flux at the TOA (W/m2)
  #
  fitCoefsFile = "fitCoefsRef0.txt"
  # compute radiative properties for CO2 (Band center, band width, emission height)
  centerNuCO2, DeltaNuCO2, ZeCO2, ZeSCO2 = CO2LWRadPropB(XCO2)
  TeCO2 = Tas+ZeCO2*dTdZ # emission temperature for CO2
  # compute radiative properties for H2O (absorbtivity and emission height)
  MeanAbsH2O, ZeH2O, ZeSH2O = RadPropLW_H2O(MH2O,fitCoefsFile)
  TeH2O = Tas+ZeH2O*dTdZ  # emission temperature for H2O
  # Flux at the TOA with only H2O
  FToaH2O = MeanAbsH2O * stefanBoltzmannLaw(TeH2O) + (1.-MeanAbsH2O) * stefanBoltzmannLaw(Ts)
  # Impact of CO2 on the flux at the TOA
  DeltaFluxCO2 = ( planckFunctionFlux(centerNuCO2, TeCO2)
                   - MeanAbsH2O*planckFunctionFlux(centerNuCO2, TeH2O)
                   - (1.- MeanAbsH2O) *planckFunctionFlux(centerNuCO2, Ts) ) *  DeltaNuCO2
  # Flux at the TOA with both H2O and CO2
  FupToa = FToaH2O + DeltaFluxCO2

  # Flux at the surface with both H2O and CO2
  TeSH2O = Tas + ZeSH2O*dTdZ   # emission temperature toward surface for H2O
  TeSCO2 = Tas + ZeSCO2*dTdZ   # emission temperature toward surface for CO2
  #
  FdnSrf = MeanAbsH2O * stefanBoltzmannLaw(TeSH2O) + (1.-MeanAbsH2O)*planckFunctionFlux(centerNuCO2, TeSCO2)*DeltaNuCO2
  # 
  return FupToa, FdnSrf
"""
  
# ## Shortwave radiation 
# ### SW model 

# ===========================
def transm_sw(M_h2o):
    """
    Transmission of the wole atmosphere in the SW as a function of 
    the water vapour amount
    in: M_h2o: water vapour amount (kg/m2)
    """
    tau_sw=np.sqrt(0.004*M_h2o)  # Optical thickness in the SW
    tr_sw = np.exp(-tau_sw)      # Transmission
    return tr_sw

# ===========================
def SWRadFlux(Fi_sw, Alb, M_h2o, Alb_model="toa"):
    """
    Compute SW radiative fluxes. The reflection is supposed to occur either 
    at the surface (Alb_model="surf") or at the top of atmosphere (Alb_model="toa")
    - Inputs : incoming solar radiation at the TOA (W/m2), planetary albedo (-), total water vapour mass (kg/m2)
    - Outputs: SW net flux at the TOA (W/m2), SW flux absorbed by the surface (W/m2),
               SW flux absorbed by the atmosphere (W/m2)
    """
    # The reflection is supposed to occur either at the surface (Alb_model="surf")
    # or at the top of atmosphere (Alb_model="toa")
    #
    # Transmitivity in the SW
    Tr_sw = transm_sw(M_h2o)
    # Absorbtivity in the SW
    Ab_sw = 1. - Tr_sw
    # Solar flux absorbed by the atmosphere.
    if Alb_model=="surf":
        R_sw_atm = Fi_sw*Ab_sw*(1. + Tr_sw*Alb)
    if Alb_model=="toa":
        R_sw_atm = Fi_sw*(1.-Alb)*Ab_sw
    # Solar flux absorbed by the surface
    R_sw_sfc = Fi_sw*(1.-Alb)*Tr_sw
    # Solar net flux at the TOA = flux absorbed by the atmosphere +
    #                             flux absorbed by the surface
    R_sw_toa = R_sw_atm + R_sw_sfc
    #
    return R_sw_toa, R_sw_sfc, R_sw_atm
#
# ===========================
def LWRadFlux(X_CO2, m_H2O, Ts, Tas, dTdz, h_e, nuRange = np.linspace(1,2500,100), CYES = True):
  """
	Compute the LW flux
	- Inputs : CO2 (en ppmv), total water vapour mass (kg/m2), surface temperature (K), air surface temperature (K), temperature vertical gradient (K/km), characteristic height of water vapour decrease (km), wave number range (cm-1), flag for WV continuum flag, flag to adjust temperature to reference profile
	 - Outputs : Upward radiative flux at the TOA (W/m2), downward radiative flux at the surface (W/m2), upward radiative flux at the surface (W/m2)
  """
  # ------------------------------------------
  R_lw_toa = F_atmosphere_up_LW(X_CO2, m_H2O, Ts, Tas, dTdz, h_e, nuRange = nuRange, CYES = CYES)[0]
  R_lw_dn_srf = F_atmosphere_down_LW(X_CO2, m_H2O, Tas, dTdz, h_e, nuRange = nuRange, CYES = CYES)[0]
  R_lw_up_srf = Stefan_Boltzmann(Ts)
  return R_lw_toa, R_lw_dn_srf, R_lw_up_srf
