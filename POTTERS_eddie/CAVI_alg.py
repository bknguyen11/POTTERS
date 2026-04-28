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
# expectation_log_pi_k = np.zeros(K)
# for k in range(K):
#     if k < K_tilde:
#         expectation_log_pi_k[k] = np.log(0.5* + 0.5*1/K)
#     else: 
#         expectation_log_pi_k[k] = np.log(0.5*1/K)

#Define E(\ln |\Sigma|)
# @nb.njit
def expectation_log_det_Sigma(nu, C, K_tilde, K_prime):       #NOTE that C parameter of invW
    K = K_tilde + K_prime
    D = C.shape[1]
    expected_log_det_Sigma = np.zeros(K)  
    for k in range(K):
        term1 = np.sum([psi((nu[k] + 1 - i) / 2) for i in range(1, D + 1)])
        sign, logabsdet = np.linalg.slogdet(C[k])  
        if sign <=0:
            # warnings.warn(f"Warning: det_C_k = {det_C_k} at component {k} is too small or non-positive. Cannot take log.")
            print(f"det_C_k at component {k} is non-positive")
            raise ValueError(f"Error: det_C_k is non-positive. Cannot take log.")
        else:
            expected_log_det_Sigma[k] = -D * np.log(2) + logabsdet - term1 
    return expected_log_det_Sigma

#Define E(Mahalanobis distance) 
@nb.njit
def expectation_difference(X, m_0, b_0, v_0, C_0, K_tilde, K_prime): 
    K = K_tilde + K_prime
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


@nb.njit
def log_B(psi_k, nu_k):
    D = psi_k.shape[0]
    sign, log_det_psi = np.linalg.slogdet(psi_k)
    # log_det_psi = np.log(np.linalg.det(psi_k)) 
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
    # Compute the entropy H[Sigma]
    H_sigma = log_B_nu_psi - (nu_k + D + 1) / 2 * expect_log_det_Sigma_k - (nu_k * D) / 2
    return H_sigma 


#The expectation of M(z) in the c update
@nb.njit
def M_under_expectation(c_0, Lambda, N1, N2, K):
    N = N1 * N2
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
            
        for l_x in range(l_x_min,l_x_max):
            for l_y in range(l_y_min,l_y_max):
                if l_x!=1 or l_y!=1:
                    j_neighbour = i+(-1+l_x)+(-1+l_y)*x_offset
                    for k in range(K):
                    # zi = np.argmax(c_0[i,:])
                        # if k < K_tilde:
                        #     for h in range(K):
                        #         if h < K_tilde:
                        #             result[i,k] += Lambda[k, h] * c_0[j_neighbour, h]
                        #         else: 
                        #             result[i,k] += Lambda[k,h] * c_0[j_neighbour, h]
                        # else:
                        #     for h in range(K):
                        #         result[i,k] += Lambda[k,h] * c_0[j_neighbour, h]
                        
                        # for h in range(K):
                        #     result[i,k] += Lambda[k,h] * c_0[j_neighbour, h]
                        result[i,k]+= np.dot(Lambda[k,:], c_0[j_neighbour,:])
    return result


#The expectation of M(z) in the ELBO
@nb.njit
def M_under_expectation_elbo(c_0, Lambda, N1, N2, K_tilde, K_prime):
    N = N1 * N2
    K = K_tilde + K_prime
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

        for l_x in range(l_x_min,l_x_max):
            for l_y in range(l_y_min,l_y_max):
                if l_x!=1 or l_y!=1:
                    j_neighbour = i+(-1+l_x)+(-1+l_y)*x_offset
                    if j_neighbour > i:
                        for k in range(K): 
                            for h in range(K):
                                # if k < K_tilde and h < K_tilde:
                                #     result+=Lambda[k,h] * c_0[i,k] * c_0[j_neighbour,h]
                                # elif k >= K_tilde and h >= K_tilde: 
                                #     result+=Lambda[k,h] * c_0[i,k] * c_0[j_neighbour,h]
                                # else: 
                                result+=Lambda[k,h] * c_0[i,k] * c_0[j_neighbour,h]
    return result

# %%
''' Define common terms'''
#Define N_k, S_k, x_bar 
@nb.njit
def common_terms(X, c, K_tilde, K_prime):
    K = K_tilde + K_prime
    D = X.shape[1]
    
    N_k = np.sum(c, axis=0)
    
    x_bar = np.zeros((K, D))
    S_k = np.zeros((K, D, D))
        
    for k in range(K):
        if N_k[k] > 0:
            for i in range(X.shape[0]):
                x_bar[k,:] += c[i, k]* X[i,:]
            x_bar[k,:] = x_bar[k,:]/ N_k[k]
        else: 
            x_bar[k,:] = 0 


    S_k= np.zeros((K, D, D))
    for k in range(K):
        if N_k[k] > 0:
            for i in range(X.shape[0]):
                diff = X[i,:] - x_bar[k,:]
                S_k[k] += c[i,k]*np.outer(diff,diff)
            S_k[k] = S_k[k] / N_k[k]
        else: 
            S_k[k] = 0*np.eye(D)

    return N_k, x_bar, S_k


''' Update parameters '''
#Update parameters c_ik 
# @nb.njit
def update_c(X, pi_k, M_term, m_0, b_0, v_0, C_0, K_tilde, K_prime):
    K = K_tilde + K_prime
    D = m_0.shape[1]
    N = X.shape[0]
    log_c_t = np.zeros((N,K))
    expect_log_det_Sigma = expectation_log_det_Sigma(v_0, C_0, K_tilde, K_prime)
    expect_difference = expectation_difference(X, m_0, b_0, v_0, C_0, K_tilde, K_prime) 
    expect_log_pi_k = np.log(pi_k)
    
    for k in range(K):
        log_c_t[:,k] = -1/2* expect_log_det_Sigma[k] + (
                -1/2 * expect_difference[:,k]
                - D/2 * np.log(2*np.pi)
                + expect_log_pi_k[k]
                + M_term[:,k])
    log_sum = logsumexp(log_c_t, axis=1, keepdims=True)  #take exponential, then sum, then log
    log_c_t -= log_sum   #log c'_ik = (log_c_t - log_sum)
    c_t = np.exp(log_c_t)
    return c_t


#Update parameters for mu_k
@nb.njit
def update_mu(N_k, x_bar, 
              beta_k_tilde, eta_k_tilde, 
              kappa_0, eta_0_prime, 
              K_tilde, K_prime):    
    K = K_tilde + K_prime
    D = x_bar.shape[1]
    m_t = np.zeros((K, D)) 
    #old clusters
    for k in range(K_tilde):
        m_t[k,:] = (beta_k_tilde[k] * eta_k_tilde[k,:] + N_k[k] * x_bar[k,:]) / (beta_k_tilde[k] + N_k[k])
    
    # new clusters
    for k in range(K_tilde, K):
        idx = k - K_tilde
        m_t[k,:] = (kappa_0[idx] * eta_0_prime[idx,:] + N_k[k] * x_bar[k,:]) / (kappa_0[idx] + N_k[k])
    return m_t


#Update parameters for Sigma_k 
@nb.njit
def update_Sigma(N_k,  x_bar, S_k, 
                 beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, 
                 kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                 K_tilde, K_prime):
    K = K_tilde + K_prime 
    D = x_bar.shape[1]
    v_t = np.zeros(K) 
    C_t = np.zeros((K,D,D))
    for k in range(K_tilde): 
        v_t[k] = nu_k_tilde[k] + N_k[k]
        
        diff = x_bar[k] - eta_k_tilde[k,:]
        coeff = (N_k[k]* beta_k_tilde[k])/(N_k[k] + beta_k_tilde[k])
        C_t[k] = psi_k_tilde[k] + N_k[k]*S_k[k] + coeff* np.outer(diff,diff)
        
    for k in range(K_tilde, K): 
        idx = k - K_tilde  
        v_t[k] = nu_0_prime[idx] + N_k[k]
        
        diff = x_bar[k] - eta_0_prime[idx,:]
        coeff = (N_k[k]* kappa_0[idx])/(N_k[k] + kappa_0[idx])
        C_t[k] = psi_0_prime[idx] + N_k[k]*S_k[k] + coeff* np.outer(diff,diff)
        
    return v_t, C_t
'''End define update functions '''

# %%
# ''' Calculate the ELBO for each clusters'''
# # @nb.njit
# def compute_elbo(beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde,
#                  kappa_0, eta_0_prime, nu_0_prime, psi_0_prime, 
#                  m_t, c_t,
#                  v_t, C_t, b_t,
#                  expect_log_pi_k,
#                  N_k, x_bar, S_k, M_elbo,
#                  K_prime, K_tilde):
#     K = K_prime + K_tilde
#     D = m_t.shape[1]
#     C_t_inv = np.linalg.inv(C_t)
#     #Some common functions
#     expect_log_det_Sigma= expectation_log_det_Sigma(v_t, C_t, K_tilde, K_prime) 
#     elbo_k = np.zeros(K)
    
#     #TERM 1: E(p(x|z,pi,mu,Sigma) 
#     for k in range(K):
#         diff = x_bar[k] - m_t[k,:]   
#         elbo_k[k] += 0.5 * (
#             N_k[k] * (-D*np.log(2*np.pi)
#                       - expect_log_det_Sigma[k]
#                       - D/b_t[k]
#                       - v_t[k] * (diff.T @ C_t_inv[k] @ diff)
#                       - v_t[k] * np.trace(S_k[k] @ C_t_inv[k]))
#         )
#     # print("term1",term1)

#     #TERM 2: E(p(z|pi))  
#     for k in range(K):
#         elbo_k[k] += np.sum(c_t[:, k] * expect_log_pi_k[k])
    
#     #TERM 4: E(p(mu, Sigma))
#     for k in range(K_tilde):
#         trace_term = v_t[k] * np.trace(np.dot(psi_k_tilde[k], C_t_inv[k]))
#         diff = m_t[k,:] - eta_k_tilde[k,:]
#         quadratic_term_term4 = beta_k_tilde[k] * v_t[k] * np.dot(diff.T, np.dot(C_t_inv[k], diff))
#         B_term = log_B(psi_k_tilde[k], nu_k_tilde[k])
        
#         elbo_k[k] += (
#             -1/2 * (nu_k_tilde[k] + D + 2 )* expect_log_det_Sigma[k] 
#             - 1/2 * trace_term
#             + D/2*np.log(beta_k_tilde[k]/ (2* np.pi))
#             - 1/2 *quadratic_term_term4 
#             - D* beta_k_tilde[k]/ (2*b_t[k])  
#             + B_term  
#         )
    
#     for k in range(K_tilde, K):
#         trace_term = v_t[k] * np.trace(np.dot(psi_0_prime[k-K_tilde], C_t_inv[k]))
#         diff = m_t[k,:] - eta_0_prime[k-K_tilde,:]
#         quadratic_term_term4 = kappa_0[k-K_tilde]* v_t[k] * np.dot(diff.T, np.dot(C_t_inv[k], diff))
#         B_term = log_B(psi_0_prime[k-K_tilde], nu_0_prime[k-K_tilde])
        
#         elbo_k[k] += (
#             -1/2 * (nu_0_prime[k-K_tilde] + D + 2 )* expect_log_det_Sigma[k] 
#             - 1/2 * trace_term
#             + D/2*np.log(kappa_0[k-K_tilde]/ (2* np.pi))
#             - 1/2 *quadratic_term_term4 
#             - D* kappa_0[k-K_tilde]/ (2*b_t[k])  
#             + B_term  
#         )
    
#     #TERM 5: E(q(z))
#     term5_k = np.sum(
#         np.where(c_t > 0, c_t * np.log(c_t), 0.0),axis=0)
#     elbo_k -= term5_k


#     #TERM 7: E(q(mu, Sigma))
#     for k in range(K):
#         elbo_k[k] -= (
#             H(v_t[k], C_t[k], D, expect_log_det_Sigma[k]) 
#             - 0.5 * expect_log_det_Sigma[k]
#             + D/2 * np.log(b_t[k]/2*np.pi)
#             - D/2 
#             )
#     elbo = np.sum(elbo_k)
#     return elbo_k, elbo
# ''' End calculating ELBO '''

# %%
''' Calculate the ELBO '''
# @nb.njit
def compute_elbo(beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde,
                 kappa_0, eta_0_prime, nu_0_prime, psi_0_prime, 
                 m_t, c_t,
                 v_t, C_t, b_t,
                 expect_log_pi_k,
                 N_k, x_bar, S_k, M_elbo,
                 K_prime, K_tilde):
    K = K_prime + K_tilde
    D = m_t.shape[1]
    C_t_inv = np.array([np.linalg.inv(C_t[k]) for k in range(K)])
    #Some common functions
    expect_log_det_Sigma= expectation_log_det_Sigma(v_t, C_t, K_tilde, K_prime) 
    
    #TERM 1: E(p(x|z,pi,mu,Sigma) 
    term1 = np.zeros(K)
    for k in range(K): 
        diff = x_bar[k] - m_t[k,:]   
        term1[k] =  N_k[k] * (-D * np.log(2*np.pi) - expect_log_det_Sigma[k] - D/ b_t[k]
                         - v_t[k] * (diff.T @ C_t_inv[k] @diff)
                          - v_t[k] * np.trace(np.dot(S_k[k], C_t_inv[k])))
    term1 = 0.5 * np.sum(term1)
    # print("term1",term1)

    #TERM 2: E(p(z|pi))  
    term2 = np.sum(c_t * expect_log_pi_k) + M_elbo
    # print("term2", term2)

    # #TERM 3: E(p(pi))
    # sum_alpha = np.sum(alpha)
    # minus_log_R_1 = - np.sum(gammaln_nr(alpha)) + gammaln_nr(sum_alpha) 
    # term3 = minus_log_R_1 + np.sum((alpha - 1) * expect_log_pi_k) 
    # # print("term3", term3)
    
    #TERM 4: E(p(mu, Sigma))
    term4 = 0
    for k in range(K_tilde):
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
            + B_term  
        )
    #new clusters
    for k in range(K_tilde, K):
        trace_term = v_t[k] * np.trace(np.dot(psi_0_prime[k-K_tilde], C_t_inv[k]))
        diff = m_t[k,:] - eta_0_prime[k-K_tilde,:]
        quadratic_term_term4 = kappa_0[k-K_tilde]* v_t[k] * np.dot(diff.T, np.dot(C_t_inv[k], diff))
        B_term = log_B(psi_0_prime[k-K_tilde], nu_0_prime[k-K_tilde])
        
        term4 += (
            -1/2 * (nu_0_prime[k-K_tilde] + D + 2 )* expect_log_det_Sigma[k] 
            - 1/2 * trace_term
            + D/2*np.log(kappa_0[k-K_tilde]/ (2* np.pi))
            - 1/2 *quadratic_term_term4 
            - D* kappa_0[k-K_tilde]/ (2*b_t[k])  
            + B_term  
        )
    # print("term4", term4) 
    
    #TERM 5: E(q(z))
    mask = c_t > 0
    term5 = np.sum(c_t[mask] * np.log(c_t[mask]))
    # print("term5", term5)

    # #TERM 6: E(q(pi))
    # sum_a = np.sum(a_t)
    # minus_log_R_2 = - np.sum(gammaln_nr(a_t)) + gammaln_nr(sum_a) 
    # term6 = minus_log_R_2 + np.sum((a_t - 1) * expect_log_pi_k) 
    # print("term6", term6)

    #TERM 7: E(q(mu, Sigma))
    term7 = 0
    for k in range(K):
        term7 += (
            H(v_t[k], C_t[k], D, expect_log_det_Sigma[k]) 
            - 0.5 * expect_log_det_Sigma[k]
            + D/2 * np.log(b_t[k]/(2*np.pi))
            - D/2 
            )
    # print("term7", term7)
    
    return term1 + term2 + term4 - term5 - term7
''' End calculating ELBO '''

# %%
"""Run CAVI multiple times with random initialisation and return best ELBO and parameters."""
def cavi_alg(X, c_0, pi_k,
             beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, #Initialisation for old clusters
             kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,    #Initialisation for new clusters 
             Lambda,
             K_tilde, K_prime, D, N1, N2, 
             n_iterations=51, tol=1e-6,threshold = 1e-5, seed=None):
    K= K_tilde + K_prime
    prev_elbo = -np.inf
    # best_elbo = -np.inf
    elbo_history = []
    
    ''' Starting points '''
    # a_0 = alpha
        
    m_0 = np.concatenate([eta_k_tilde, eta_0_prime], axis=0) 
    b_0 = np.concatenate([beta_k_tilde,kappa_0])
    v_0 = np.concatenate([nu_k_tilde,nu_0_prime])
    C_0 = np.concatenate([psi_k_tilde, psi_0_prime],axis=0)
   
    a_t = np.zeros(K)         
    b_t = np.zeros(K)
    m_t = np.zeros((K,D))                   
    v_t = np.zeros(K)                     
    C_t = np.zeros((K,D,D))     
    
    ''' CAVI step 1'''
    cluster_assignments_0 = np.argmax(c_0, axis=1)
    # print("Cluster assignment (before updated)", cluster_assignments_0)

    N_k_t, x_bar_t, S_k_t  = common_terms(X, c_0, K_tilde, K_prime)
    print("N_k",N_k_t)
          
    for k in range(K):
        #a_t[k] = a_0[k] + N_k_t[k]
        b_t[k] = b_0[k] + N_k_t[k]
        
    m_t = update_mu(N_k_t, x_bar_t, 
                        beta_k_tilde, eta_k_tilde, 
                        kappa_0, eta_0_prime, 
                        K_tilde, K_prime)
    v_t, C_t = update_Sigma(N_k_t,  x_bar_t, S_k_t,
                                beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, 
                                kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                                K_tilde, K_prime)

    ''' CAVI Loops'''
    for iteration in range(n_iterations): 
        M_term = M_under_expectation(c_0, Lambda, N1, N2, K)
        c_t = update_c(X, pi_k, M_term, m_t, b_t, v_t, C_t,K_tilde, K_prime)
        cluster_assignments = np.argmax(c_t, axis=1)
        # print("cluster assignment", cluster_assignments)
        
        N_k_t, x_bar_t, S_k_t  = common_terms(X, c_t, K_tilde, K_prime)
        print("N_k",N_k_t)
        
    
        for k in range(K):    
            # a_t[k] = a_0[k] + N_k_t[k]
            b_t[k] = b_0[k] + N_k_t[k]
        
        m_t = update_mu(N_k_t, x_bar_t, 
                            beta_k_tilde, eta_k_tilde, 
                            kappa_0, eta_0_prime, 
                            K_tilde, K_prime)
        
        v_t, C_t = update_Sigma(N_k_t,  x_bar_t, S_k_t,
                                    beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde, 
                                    kappa_0, eta_0_prime, nu_0_prime, psi_0_prime,
                                    K_tilde, K_prime)

        ''' ELBO Calculation'''
        expect_log_pi_k = np.log(pi_k)
        M_elbo = M_under_expectation_elbo(c_t, Lambda, N1, N2, K_tilde, K_prime)   #replace c_t with c_0
        elbo = compute_elbo(beta_k_tilde, eta_k_tilde, nu_k_tilde, psi_k_tilde,
                 kappa_0, eta_0_prime, nu_0_prime, psi_0_prime, 
                 m_t, c_t,
                 v_t, C_t, b_t,
                 expect_log_pi_k,
                 N_k_t, x_bar_t, S_k_t, M_elbo,
                 K_prime, K_tilde)
        
        elbo_history.append(elbo)
        
        # Convergence check
        if abs(elbo - prev_elbo) / (abs(prev_elbo)) < tol:
            print(f"Converged after {iteration + 1} iterations")
            break

        # Update
        c_0 = c_t.copy() 
        prev_elbo = elbo
        print("ELBO value is",elbo)       
        
    #     ''' Track best run '''
    #     if elbo > best_elbo:
    #         best_elbo = elbo
    #         a_best, c_best, m_best, b_best, v_best, C_best = a_t, c_t, m_t, b_t, v_t, C_t
    #     print(f"[Restart {n_iterations+1}] ELBO: {elbo:,.4f}")

    # print(f"Best ELBO across {n_iterations} restarts: {best_elbo:,.4f}")

    return elbo, c_t, m_t, b_t, v_t, C_t, elbo_history



