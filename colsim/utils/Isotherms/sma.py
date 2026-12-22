# sma.py # SMA isotherm residual function for use with IDA solver (NB: No pH-dependency!)
import numpy as np
from numba import njit

#@njit(cache=True)
@njit(cache=False, boundscheck=True)
def sma_isotherm(q_node_prot, c_node_salt, davies_term, MW_gmol, K_sma, nu, sigma, resin_type, Lambda_current):
   """
   Calculates equilibrium fluid target concentration (c*) for a single node.
   This isotherm is based on "Protein Chromatography," Carta & Jungbauer, 2020
   
   Parameters:
   # Conditions in this node
   q_node_prot : 1D array of bound concentrations [mg/mL resin]
   c_node_salt : 1D array of salt concentrations [M]
   davies_term : Activity coefficient for z = 1 (Pabst 2007 J Crhom A) for ionic strength correction
   # Protein parameters
   MW_gmol     : 1D array of Molecular Weights [g/mol]
   K_sma       : 1D array of SMA equilibrium constants
   nu          : 1D array of protein characteristic charges at current pH TODO: Check on AEX functionality
   sigma       : 1D array of steric shielding parameters
   # Resin parameters
   resin_type  : Type of resin ("CEX" or "AEX")   
   Lambda:     : Resin ionic capacity [meq/mL resin]
   """

   # --- 0. Constants ---
   n_proteins = len(q_node_prot)
   gamma = 10**(-davies_term) # Activity coefficient for z = 1 (Pabst 2007 J Crhom A) for ionic strength correction

   # --- 1. Molar Conversion ---
   # Physics MUST be done in Molar units (mol/L)
   q_M = q_node_prot / MW_gmol                     # q_node_prot has shape (n_proteins,)

   # Extract the salt counterion concentration. Ignore buffer species adsorption for now. TODO: Add buffer adsorption to SMA isotherm.
   if resin_type == "CEX":
      c_counterion = c_node_salt[0]
   elif resin_type == "AEX":
      c_counterion = c_node_salt[1]

   # --- 3. Total site capacity site balance ---
   # Sum site occupancies across all protein species
   available_sites = float(Lambda_current - np.sum((nu + sigma) * q_M)) # Available site capacity [meq/mL resin]


   # --- 4. Calculate equilibrium target concentration c* for each protein species ---
   c_star_prot_M = np.zeros(n_proteins, dtype=np.float64)                

   for prot in range(n_proteins):
      if q_M[prot] <= 0.0:
            c_star_prot_M[prot] = 0.0
            continue
      
      # Protein Chromatography, Carta & Jungbauer, 2020
      denominator = float(K_sma[prot if K_sma.size > 1 else 0] * ((available_sites / (gamma * c_counterion))**nu[prot if nu.size > 1 else 0]))

      c_star_prot_M[prot] = q_M[prot] / denominator

   # Convert back to mass units (mg/mL) to match Cp units
   c_star_prot = c_star_prot_M * MW_gmol

   return c_star_prot
   