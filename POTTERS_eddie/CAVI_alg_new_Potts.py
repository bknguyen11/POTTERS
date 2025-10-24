# %% [markdown]
# ***This file is to define the CAVI algorithm.***

# %%
import xarray as xr
import numpy as np 
import numba as nb
from scipy.spatial.distance import cdist
from scipy.special import softmax
import matplotlib.pyplot as plt

from scipy.stats import wishart, invwishart, multivariate_normal, dirichlet
from scipy.special import digamma, gammaln,multigammaln, psi, polygamma, psi, logsumexp
from scipy.linalg import cho_factor, cho_solve
from numpy.linalg import slogdet, inv
import math
from scipy.sparse import csr_matrix

# %% [markdown]
# Define needed functions 

# %%
#Define the gammaln_nr to run the digamma function with nb.njit
coefs = np.array([
    57.1562356658629235, -59.5979603554754912,
    14.1360979747417471, -0.491913816097620199,
    .339946499848118887e-4, .465236289270485756e-4,
    -.983744753048795646e-4, .158088703224912494e-3,
    -.210264441724104883e-3, .217439618115212643e-3,
    -.164318106536763890e-3, .844182239838527433e-4,
    -.261908384015814087e-4, .368991826595316234e-5
])

@nb.njit(fastmath=True)
def gammaln_nr(z):
    """Numerical Recipes 6.1"""
    y = z
    tmp = z + 5.24218750000000000
    tmp = (z + 0.5) * np.log(tmp) - tmp
    ser = np.ones_like(y) * 0.999999999999997092

    n = coefs.shape[0]
    for j in range(n):
        y = y + 1
        ser = ser + coefs[j] / y

    out = tmp + np.log(2.5066282746310005 * ser / z)
    return out

# %%
''' Define useful functions '''
#Define E(ln\pi) 
# @nb.njit
def expectation_log_pi_k(alpha_1): 
    K = alpha_1.shape[0]
    exp_ln_pi_k = np.zeros(K)
    sum_alpha = np.sum(alpha_1)
    for k in range (K): 
        exp_ln_pi_k[k] = psi(alpha_1[k]) - psi(sum_alpha)
    return exp_ln_pi_k

#Define E(\ln |\Sigma|)
# @nb.njit
def expectation_log_det_Sigma(nu, C):       #NOTE that C parameter of invW
    K = nu.shape[0]
    D = C.shape[1]
    expected_log_det_Sigma = np.zeros(K)  
    for k in range(K):
        term1 = np.sum([psi((nu[k] + 1 - i) / 2) for i in range(1, D + 1)])
        # det_C_k = np.linalg.det(C[k])  
        sign, logabsdet = np.linalg.slogdet(C[k])  
        # if det_C_k <= 0 or det_C_k < 1e-6:
        if sign <=0:
            # warnings.warn(f"Warning: det_C_k = {det_C_k} at component {k} is too small or non-positive. Cannot take log.")
            raise ValueError(f"Error: det_C_k is non-positive. Cannot take log.")
        else:
            # expected_log_det_Sigma[k] = -D * np.log(2) + np.log(det_C_k) - term1
            expected_log_det_Sigma[k] = -D * np.log(2) + logabsdet - term1 
    return expected_log_det_Sigma

#Define E(Mahalanobis distance) 
@nb.njit
def expectation_difference(X, m_0, b_0, v_0, C_0): 
    K = m_0.shape[0]
    D = m_0.shape[1]
    N = X.shape[0]
    term = np.zeros((N,K))
    C_0_inv = np.zeros((K, D, D))
    for k in range(K):
        C_0_inv[k] = np.linalg.inv(C_0[k])
        for i in range(N):
            diff = X[i,:] - m_0[k, :] 
            term[i,k] = v_0[k] * (diff.T@C_0_inv[k]@ diff) + D/ b_0[k] 
    return term 

# def expectation_difference(X, m_0, b_0, v_0, C_0):
#     N, D = X.shape
#     K = m_0.shape[0]
#     term = np.zeros((N, K))
#     for k in range(K):
#         L, lower = cho_factor(C_0[k])      # Cholesky factorization of covariance: L is triangular matrix, lower tells lower/upper triangular matrix
#         diff = X - m_0[k]  # shape (N, D)
#         solve = cho_solve((L, lower), diff.T)  # shape (D, N) # Solve C_k^{-1} * diff^T 
#         maha_dist = np.sum(diff.T * solve, axis=0)  # shape (N,)
#         term[:, k] = v_0[k] * maha_dist + D / b_0[k]
#     return term


@nb.njit
def log_B(psi_k, nu_k):
    D = psi_k.shape[0]
    log_det_psi = np.log(np.linalg.det(psi_k) + 1e-6) 
    log_term1 = 0.5 * nu_k * log_det_psi
    log_term2 = (nu_k * D / 2) * np.log(2) + (D * (D - 1) / 4) * np.log(np.pi)
    
    log_gamma_product = 0
    for i in range(1, D + 1):
        log_gamma_product += gammaln_nr((nu_k + 1 - i) / 2)

    log_B_nu_psi = log_term1 - log_term2 - log_gamma_product
    return log_B_nu_psi

#The function H(.)  
@nb.njit
def H(nu_k, psi_k, D, expect_log_det_Sigma_k):
    log_B_nu_psi = log_B(psi_k, nu_k)
    # Compute the entropy H[Lambda]
    H_sigma = -log_B_nu_psi + (nu_k + D + 1) / 2 * expect_log_det_Sigma_k + (nu_k * D) / 2
    return H_sigma 


#The expectation of M(z) in the c update
@nb.njit
def M_under_expectation(c_0,Lambda):
    K = c_0.shape[1]
    N = c_0.shape[0]
    result = np.zeros((N,K))
    x_offset = int(N1)  
    y_offset = int(N2)    
    
    for i in range(N):
        l_x_min, l_x_max = 0, 3
        l_y_min, l_y_max = 0, 3
        
        if i<x_offset:  #Top edge 
            l_y_min = 1
        elif i>=(y_offset-1)*x_offset:  #Bottom edge
            l_y_max = 2
            
        if i%x_offset == 0:    #Right edge 
            l_x_min = 1
        elif (i+1)%x_offset == 0:  #Left edge
            l_x_max = 2
            
        # m_ik = 0
        for k in range (K):
            for h in range(K):
                for l_x in range(l_x_min,l_x_max):
                    for l_y in range(l_y_min,l_y_max):
                        if l_x!=1 or l_y!=1:
                            j_neighbour = i+(-1+l_x)+(-1+l_y)*x_offset
                            if k !=h:
                                result[i,k] +=Lambda[k,h]*c_0[j_neighbour,h]
    return result


#The expectation of M(z) in the ELBO
@nb.njit
def M_under_expectation_elbo(c_0, Lambda):
    K = Lambda.shape[0]
    N = c_0.shape[0]
    result = 0
    x_offset = int(N1)  
    y_offset = int(N2)    
    
    for i in range(N):
        l_x_min, l_x_max = 0, 3
        l_y_min, l_y_max = 0, 3
        
        if i<x_offset:  #Top edge 
            l_y_min = 1
        elif i>=(y_offset-1)*x_offset:  #Bottom edge
            l_y_max = 2
            
        if i%x_offset == 0:    #Right edge 
            l_x_min = 1
        elif (i+1)%x_offset == 0:  #Left edge
            l_x_max = 2

        for k in range(K): 
            for h in range(K):
                for l_x in range(l_x_min,l_x_max):
                    for l_y in range(l_y_min,l_y_max):
                        if l_x!=1 or l_y!=1:
                            j_neighbour = i+(-1+l_x)+(-1+l_y)*x_offset
                            if k !=h:
                                result+=Lambda[k,h]*c_0[i,k]*c_0[j_neighbour,h]
    return result


# %%
''' Define common terms'''
#Define N_k, S_k, x_bar 
@nb.njit
def common_terms(X, c):
    K = c.shape[1]
    D = X.shape[1]
    N_k = np.sum(c, axis=0) 
    x_bar = np.zeros((K,D))
    S_k = np.zeros((K,D,D))
    for k in range(K):
        if N_k[k] > 1e-8:
            x_bar[k,:] = np.dot(c[:,k],X) / N_k[k] 
            diff = X - x_bar[k,:]
            S_k[k] = (diff.T * c[:,k]) @ diff / N_k[k]
        else:
            x_bar[k,:] = 0
            S_k[k] = np.zeros((D,D))
    return N_k, x_bar, S_k 

''' Update parameters '''
#Update parameters c_ik 
# @nb.njit
def update_c(X,M, m_0, a_0, b_0, v_0, C_0):
    K = m_0.shape[0] 
    D = m_0.shape[1]
    N = X.shape[0]
    log_c_t = np.zeros((N,K))
    expect_log_det_Sigma = expectation_log_det_Sigma(v_0, C_0) 
    # print("expectation of log_det_Sigma",expect_log_det_Sigma)
    expect_difference = expectation_difference(X, m_0, b_0, v_0, C_0) 
    expect_log_pi_k = expectation_log_pi_k(a_0)
    # for i in range(N):
    for k in range(K):
        log_c_t[:,k] = -1/2* expect_log_det_Sigma[k] + (
            -1/2 * expect_difference[:,k]
            - D/2 * np.log(2*np.pi)
            + expect_log_pi_k[k]
            + M[:,k])
    # log_c_t -= log_c_t.max(axis=1, keepdims=True)
    # c_t = np.exp(log_c_t)
    # c_t = c_t/(c_t.sum(axis = 1, keepdims = True))  #My feeling is that the denominator is not correct when we minus the max.
    log_sum = logsumexp(log_c_t, axis=1, keepdims=True)  # (N, 1)
    log_c_t -= log_sum   #c'_ik = exp(log_c_t - log_sum)
    c_t = np.exp(log_c_t)
    return c_t


#Update parameters for mu_k
@nb.njit
def update_mu(N_k, x_bar, beta_k_tilde, eta_k_tilde):
    K = N_k.shape[0]
    D = x_bar.shape[1]
    m_t = np.zeros((K, D)) 
    term = np.zeros((K,D))
    for k in range(K):
        term[k,:] = beta_k_tilde[k] * eta_k_tilde[k,:] + N_k[k] * x_bar[k] 
        m_t[k,:] = term[k,:]/ (beta_k_tilde[k] + N_k[k])
    return m_t


#Update parameters for Sigma_k 
@nb.njit
def update_Sigma(N_k, x_bar, S_k, beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde):
    K = N_k.shape[0]
    D = x_bar.shape[1]
    v_t = np.zeros(K) 
    C_t = np.zeros((K,D,D))
    for k in range(K): 
        v_t[k] = nu_k_tilde[k] + N_k[k]
        diff = x_bar[k] - eta_k_tilde[k,:]
        coeff = (N_k[k]* beta_k_tilde[k])/(N_k[k] + beta_k_tilde[k])
        # coeff = (N_k[k] + beta_k[k])/(N_k[k]* beta_k[k])
        C_t[k] = psi_k_tilde[k] + N_k[k]*S_k[k] + coeff* np.outer(diff,diff)
    return v_t, C_t
'''End define update functions '''

# %%
''' Calculate the ELBO '''
# @nb.njit
def compute_elbo(beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde,
                 alpha, a, m_t, c_t,
                 v_t, C_t, b_t,
                 N_k, x_bar, S_k, M_elbo):
    K = m_t.shape[0]
    D = m_t.shape[1]
    C_t_inv = np.linalg.inv(C_t)
    #Some common functions
    expect_log_det_Sigma= expectation_log_det_Sigma(v_t, C_t) 
    expect_log_pi_k = expectation_log_pi_k(a)
    
    #TERM 1: E(p(x|z,pi,mu,Sigma) 
    term1 = np.zeros(K)
    for k in range(K): 
        diff = x_bar[k] - m_t[k,:]   
        term1[k] =  N_k[k] * (-D * np.log(2*np.pi) - expect_log_det_Sigma[k] - D/ b_t[k]
                         - v_t[k] * (diff.T @ C_t_inv[k] @diff)
                          - v_t[k] * np.trace(np.dot(S_k[k], C_t_inv[k])))
    term1 = 0.5 * np.sum(term1)

    #TERM 2: E(p(z|pi))
    term2 = np.sum(c_t * expect_log_pi_k) + np.sum(M_elbo)

    #TERM 3: E(p(pi))
    sum_alpha = np.sum(alpha)
    log_R_1 = - np.sum(gammaln_nr(alpha)) + gammaln_nr(sum_alpha) 
    term3 = log_R_1 + np.sum((alpha - 1) * expect_log_pi_k) 

    #TERM 4: E(p(mu, Sigma))
    term4 = 0
    for k in range(K):
        trace_term = v_t[k] * np.trace(np.dot(psi_k_tilde[k], C_t_inv[k]))
        diff = m_t[k,:] - eta_k_tilde[k,:]
        quadratic_term_term4 = beta_k_tilde[k] * v_t[k] * np.dot(diff.T, np.dot(C_t_inv[k], diff))
        B_term = log_B(psi_k_tilde[k], nu_k_tilde[k])
        
        term4 += (
            -1/2 * (nu_k_tilde[k] + D + 2 )* expect_log_det_Sigma[k] 
            - 1/2 * trace_term
            + D/2*np.log(beta_k_tilde[k]/ (2* np.pi))
            - 1/2 *quadratic_term_term4 
            - D* beta_k_tilde[k]/ (2*b_t[k])  
            + B_term  #dont multiply by K as we will sum up to K later
        )
    
    #TERM 5: E(q(z))
    mask = c_t > 0
    term5 = np.sum(c_t[mask] * np.log(c_t[mask]))

    #TERM 6: E(q(pi))
    sum_a = np.sum(a)
    log_R_2 = - np.sum(gammaln_nr(a)) + gammaln_nr(sum_a) 
    term6 = log_R_2 + np.sum((a - 1) * expect_log_pi_k) 

    #TERM 7: E(q(mu, Sigma))
    term7 = 0
    for k in range(K):
        term7 += (
            -H(v_t[k], C_t[k], D, expect_log_det_Sigma[k]) 
            - 0.5 * expect_log_det_Sigma[k]
            + D/2 * np.log(b_t[k]/2*np.pi)
            - D/2 
            )
    
    return term1 + term2 + term3 + term4 - term5 - term6 - term7
''' End calculating ELBO '''

# %%
"""Run CAVI multiple times with random initialisation and return best ELBO and parameters."""

def cavi_alg(X, c_0, alpha, 
             beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, Lambda,
             n_iterations=51, tol=1e-6, seed=None):
    a_0 = alpha
    m_0 = eta_k_tilde
    b_0 = beta_k_tilde
    v_0 = nu_k_tilde
    C_0 = psi_k_tilde

    prev_elbo = -np.inf
    # m_history = []
    # m_history = [mean_correct.copy()]

    N_k_t, x_bar_t, S_k_t = common_terms(X, c_0)
    a_t = a_0 + N_k_t
    b_t = b_0 + N_k_t
    # b_t = 1.0 / (1.0 / beta_k_tilde + N_k_t)
    m_t = update_mu(N_k_t, x_bar_t, b_0, m_0)
    # m_history.append(m_t.copy())
    v_t, C_t = update_Sigma(N_k_t, x_bar_t, S_k_t, b_0, m_0, v_0, C_0)

    for iteration in range(n_iterations): 
        M = M_under_expectation(c_0,Lambda)
        c_t = update_c(X, M, m_t, a_t, b_t, v_t, C_t)
        cluster_assignments = np.argmax(c_t, axis=1)
        print(cluster_assignments)
        N_k_t, x_bar_t, S_k_t = common_terms(X, c_t)
        print("N_k (updated)",N_k_t)
        a_t = alpha + N_k_t
        b_t = beta_k_tilde + N_k_t
        # b_t = 1.0 / (1.0 / beta_k_tilde + N_k_t)
        m_t = update_mu(N_k_t, x_bar_t, beta_k_tilde, eta_k_tilde)
        # m_history.append(m_t.copy())
        print("Mean values of each clusters",m_t)
        v_t, C_t = update_Sigma(N_k_t, x_bar_t, S_k_t, beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde)
        
        # ELBO
        M_elbo = M_under_expectation_elbo(c_t,Lambda)
        elbo = compute_elbo(beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde,
                            alpha, a_t, m_t, c_t,
                            v_t, C_t, b_t,
                            N_k_t, x_bar_t, S_k_t, M_elbo)

        # Convergence check
        if abs(elbo - prev_elbo) / (abs(prev_elbo)) < tol:
            print(f"Converged after {iteration + 1} iterations")
            break

        # Update
        c_0, a_0, b_0, m_0, v_0, C_0 = c_t, a_t, b_t, m_t, v_t, C_t
        prev_elbo = elbo
        print("ELBO value is",elbo)
        # m_history = np.array(m_history)

    return elbo, a_t, c_t, m_t, b_t, v_t, C_t



