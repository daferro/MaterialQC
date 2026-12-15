# ============================================== #
#  Constantes físicas (SI) para los cuadernos    #
#  de Química Cuántica                           #
# ---------------------------------------------- #
#  CODATA 2022 (h, c, e, k_B y N_A son exactas)  #
# ============================================== #
import numpy as np

h      = 6.62607015e-34        # constante de Planck, J s
hbar   = h/(2*np.pi)           # J s
c_0    = 299792458.0           # velocidad de la luz, m/s
q_e    = 1.602176634e-19       # carga elemental, C (y J por eV)
k_B    = 1.380649e-23          # constante de Boltzmann, J/K
NA     = 6.02214076e23         # constante de Avogadro, 1/mol
m_e    = 9.1093837139e-31      # masa del electrón, kg
m_u    = 1.66053906892e-27     # unidad de masa atómica, kg
eps0   = 8.8541878188e-12      # permitividad del vacío, F/m

# ---- unidades atómicas ----
a_0    = 5.29177210544e-11     # radio de Bohr, m
Eh     = 4.3597447222060e-18   # hartree, J

# ---- conversiones útiles ----
EV      = q_e                  # J por eV
HARTREE_EV    = Eh/q_e         # eV por hartree (27.2114)
HARTREE_KJMOL = Eh*NA/1000     # kJ/mol por hartree (2625.50)
CM1     = h*c_0*100            # J por cm^-1
ANG     = 1e-10                # m por Å
NM      = 1e-9                 # m por nm

# ---- constantes de Rydberg ----
R_INF  = 10973731.568157       # m^-1 (núcleo de masa infinita)
ME_MP  = 5.446170214889e-4     # m_e/m_p
R_H    = R_INF/(1.0 + ME_MP)   # m^-1 (átomo de H, masa reducida)

# ---- masas isotópicas (u) ----
MASAS = {"H": 1.00782503, "D": 2.01410178, "N": 14.00307401,
         "C": 12.0, "Cl35": 34.96885268, "Cl37": 36.96590260}
