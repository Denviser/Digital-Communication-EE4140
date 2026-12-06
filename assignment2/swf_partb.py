import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz


def create_2_Pam_symbols(total_num_symbols,average_energy):
    output_symbols=np.zeros(total_num_symbols)
    scaling_factor_energy=average_energy #As the average energy for 2PAM is 1
    for i in range(total_num_symbols):
        r=np.random.rand()
        if r<0.5:
            output_symbols[i]=-1
        else:
            output_symbols[i]=1
    return output_symbols*np.sqrt(scaling_factor_energy),np.array([-1,1])*np.sqrt(scaling_factor_energy)
def find_nearest_basis(curr_symbol,basis_symbols):
    min_index=np.argmin(np.abs(curr_symbol-basis_symbols))
    return basis_symbols[min_index]


def find_P_symbol_error(input_symbols,equalised_symbols,basis_symbols,delay=0):
    num_errors=0
    for i in range(len(equalised_symbols)-delay):
        if find_nearest_basis(input_symbols[i],basis_symbols)!=find_nearest_basis(equalised_symbols[i+delay],basis_symbols):
            #print(input_symbols[i],find_nearest_basis(input_symbols[i]),equalised_symbols[i],find_nearest_basis(equalised_symbols[i],basis_symbols))
            num_errors=num_errors+1
    return num_errors/(len(equalised_symbols)-delay)

def make_decision(input_symbols,equalised_symbols,basis_symbols,delay=0):
    out = []
    for i in range(len(equalised_symbols)-delay):
        out.append(find_nearest_basis(equalised_symbols[i+delay],basis_symbols))
    return out
    # return num_errors/(len(equalised_symbols)-delay)

def create_R_matrix(channel_coefficients,channel_order,equaliser_order,signal_energy,noise_variance):
    """So in order to create the first row of the R matrix we autocorrelate the channel coefficients and then all the elements in the
    diagonal are the same."""
    first_row=np.correlate(channel_coefficients,channel_coefficients,mode="full")[channel_order-1:]
    #print(first_row)
    output_R_matrix=np.zeros((equaliser_order,equaliser_order))
    for row_num in range(equaliser_order):
        for col_shift in range(channel_order):
            if row_num+col_shift>=equaliser_order:
                continue

            if col_shift==0:
                output_R_matrix[row_num][row_num+col_shift]=first_row[col_shift]*(signal_energy)+noise_variance
            else:
                output_R_matrix[row_num][row_num+col_shift]=first_row[col_shift]*(signal_energy)

    """The matrix is symmetric so we set the rest of the elements"""
    for row_num in range(equaliser_order):
        for col_num in range(row_num):
            output_R_matrix[row_num][col_num]=np.conj(output_R_matrix[col_num][row_num]) 
    return output_R_matrix

def create_P_vector(channel_coefficients,channel_order,equaliser_order,signal_energy,delay_samples):
    p_vector=np.zeros(equaliser_order)
    i=0
    while(delay_samples-i>=0 and i<channel_order):
        if delay_samples-i>=equaliser_order:
            i=i+1
            continue
        p_vector[delay_samples-i]=(signal_energy)*channel_coefficients[i]
        i=i+1
    
    p_vector=np.reshape(p_vector,(equaliser_order,1))
    return p_vector


def create_R_matrix_DFE(channel_coefficients,channel_order,equaliser_FF_order,equaliser_FB_order,signal_energy,noise_variance,delay):
    #we just need to get first row then just extend diagonally as it is toeplitz
    if equaliser_FF_order<channel_order:
        raise ValueError("You cannot have equaliser FF order less than channel order for DFE")
    first_row_first_part=signal_energy*np.correlate(channel_coefficients,channel_coefficients,mode="full")[channel_order-1:]
    first_row_first_part=np.pad(first_row_first_part,(0,equaliser_FF_order-channel_order),"constant",constant_values=(0,0))

    R_ff=toeplitz(first_row_first_part)+noise_variance * np.eye(equaliser_FF_order)

    R_fb=np.zeros((equaliser_FF_order,equaliser_FB_order))
    for i in range(equaliser_FF_order):
        for j in range(equaliser_FB_order):
            if delay+j-i+1<0 or delay+j-i+1>=channel_order:
                continue
            R_fb[i][j]=channel_coefficients[delay+j-i+1]*signal_energy

    #The Ik matrix
    R_bb=signal_energy*np.eye(equaliser_FB_order)
    

    #Joining the matrices
    R_mat = np.block([[R_ff, R_fb], 
                          [R_fb.T, R_bb]])
    #print("R matrix is",R_mat)
    return R_mat


def create_P_matrix_DFE(channel_coefficients,channel_order,equaliser_FF_order,equaliser_FB_order,signal_energy,delay):
    P_vec=np.zeros(equaliser_FF_order+equaliser_FB_order)
    for i in range(equaliser_FF_order):
        if delay-i<channel_order and delay-i>=0:
            P_vec[i]=(signal_energy)*channel_coefficients[delay-i]
        else:
            P_vec[i]=0
    
    P_vec=P_vec.reshape((equaliser_FF_order+equaliser_FB_order,1))
    return P_vec

def create_DFE_filter(channel_coefficients,channel_order,equaliser_FF_order,equaliser_FB_order,signal_energy,noise_variance,delay):
    R_mat=create_R_matrix_DFE(channel_coefficients,channel_order,equaliser_FF_order,equaliser_FB_order,signal_energy,noise_variance,delay)
    P_vec=create_P_matrix_DFE(channel_coefficients,channel_order,equaliser_FF_order,equaliser_FB_order,signal_energy,delay)
    return np.linalg.solve(R_mat,P_vec),P_vec



def find_mse(input_symbols,equalised_symbols):
    return np.mean(np.power(np.abs(input_symbols-equalised_symbols),2))

def find_theoretical_Jmin(signal_energy,wiener_filter,p_vec):
    return signal_energy-np.matmul(np.transpose(p_vec),wiener_filter)

def find_optimal_N_delta(signal_energy,channel_coefficients,noise_variance):
    current_J_min=1e5 #Some large number
    optimal_N=0
    optimal_delay=0
    for equaliser_order in range(3,15):
        for delay_samples in range(0,10):
            R_mat=create_R_matrix(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,noise_variance)
            P_vec=create_P_vector(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,delay_samples)
            stastical_wiener_filter=np.linalg.solve(R_mat,P_vec)
            J_min=find_theoretical_Jmin(signal_energy,stastical_wiener_filter,P_vec)
            if J_min<current_J_min:
                current_J_min=J_min
                optimal_N=equaliser_order
                optimal_delay=delay_samples
            #print(f"Theoretical Jmin for delay={delay_samples} and N={equaliser_order} is {find_theoretical_Jmin(signal_energy,stastical_wiener_filter,P_vec)}")
    return optimal_N,optimal_delay


def print_optimal_wiener_filter(signal_energy,equaliser_order,delay_samples,channel_coefficients,noise_variance):
    R_mat=create_R_matrix(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,noise_variance)
    P_vec=create_P_vector(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,delay_samples)
    swf=np.linalg.solve(R_mat,P_vec)
    print("The optimal wiener filter for N=",equaliser_order,"and delay=",delay_samples,"is\n",swf)
    print("The Jmin for this configuration is",find_theoretical_Jmin(signal_energy,swf,P_vec))

def find_optimal_wiener_filter(signal_energy,equaliser_order,delay_samples,channel_coefficients,noise_variance):
    R_mat=create_R_matrix(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,noise_variance)
    P_vec=create_P_vector(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,delay_samples)
    swf=np.linalg.solve(R_mat,P_vec)
    return swf

def plot_ser_vs_snr(signal_energy,equaliser_order,delay_samples,channel_coefficients,total_num_symbols):
    SNR_array=np.arange(0,21,2)
    ser_array=np.zeros(len(SNR_array))
    input_symbols,basis_symbols=create_2_Pam_symbols(total_num_symbols,signal_energy)
    for SNR in range(0,21,2):
        noise_variance=signal_energy*np.power(10,-SNR/10)
        channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:len(input_symbols)]+np.sqrt(noise_variance)*np.random.randn(len(input_symbols))
        wiener_filter=find_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=equaliser_order,delay_samples=delay_samples,channel_coefficients=channel_coefficients,noise_variance=noise_variance)
        wiener_filter_flattened=np.squeeze(wiener_filter)
        equalised_symbols=np.convolve(channel_output_symbols,wiener_filter_flattened,mode="full")[:len(channel_output_symbols)]
        ser_array[SNR//2]=find_P_symbol_error(input_symbols,equalised_symbols,basis_symbols,delay=delay_samples)
    
    plt.plot(SNR_array,np.log10(np.maximum(ser_array,1e-10)),marker='o', linewidth=2, 
                markersize=8,label="SWF")
    plt.title("Symbol Error Rate (SER) vs SNR for 2-PAM",fontsize=14, fontweight='bold')
    
    plt.xlabel('10 log₁₀(SNR) [dB]', fontsize=13, fontweight='bold')
    plt.ylabel('log₁₀(SER)', fontsize=13, fontweight='bold')
    #plt.show()


def get_equalised_symbols_for_dfe(dfe_filter,dfe_ff_order,dfe_fb_order,input_symbols,channel_output_symbols,delay_samples,basis_symbols):
    ff_filter=dfe_filter[0:dfe_ff_order]
    fb_filter=dfe_filter[dfe_ff_order:]
    decision_arr=np.array([input_symbols[1] for i in range(len(input_symbols))])
    forward_symbols=np.convolve(channel_output_symbols,ff_filter,mode="full")
    for initial_ind in range(delay_samples,dfe_ff_order):
        decision_arr[initial_ind-delay_samples]=find_nearest_basis(forward_symbols[initial_ind],basis_symbols)

    for k in range(dfe_ff_order,len(channel_output_symbols)):
        curr_prediction=np.dot(channel_output_symbols[k-dfe_ff_order:k],ff_filter[::-1])-np.dot(decision_arr[k-delay_samples-dfe_fb_order-1:k-delay_samples-1],fb_filter[::-1])
        decision_arr[k-delay_samples]=find_nearest_basis(curr_prediction,basis_symbols)

    return np.array(decision_arr)


def plot_ser_vs_snr_dfe(signal_energy,equaliser_ff_order,equaliser_fb_order,delay_samples,channel_coefficients,total_num_symbols,basis_symbols):
    SNR_array=np.arange(0,21,2)
    ser_array=np.zeros(len(SNR_array))
    input_symbols,basis_symbols=create_2_Pam_symbols(total_num_symbols,signal_energy)
    for SNR in range(0,21,2):
        noise_variance=signal_energy*np.power(10,-SNR/10)
        channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:len(input_symbols)]+np.sqrt(noise_variance)*np.random.randn(len(input_symbols))
        wiener_filter,_=create_DFE_filter(signal_energy=signal_energy,equaliser_FF_order=equaliser_ff_order,equaliser_FB_order=equaliser_fb_order,delay=delay_samples,channel_coefficients=channel_coefficients,noise_variance=noise_variance,channel_order=len(channel_coefficients))
        wiener_filter_flattened=np.squeeze(wiener_filter)
        equalised_symbols=get_equalised_symbols_for_dfe(wiener_filter_flattened,equaliser_ff_order,equaliser_fb_order,input_symbols,channel_output_symbols,delay_samples,basis_symbols)
        
        num_errors=np.sum(input_symbols!=equalised_symbols)
        ser_array[SNR//2]=num_errors/len(input_symbols)
        #ser_array[SNR//2]=find_P_symbol_error(input_symbols,equalised_symbols,basis_symbols,delay=delay_samples)
    
    plt.plot(SNR_array,np.log10(np.maximum(ser_array,1e-10)),marker='o', linewidth=2, 
                markersize=8,label="DFE")
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()
    plt.show()


def main():
    total_num_symbols=50000
    SNR=15
    channel_coefficients=np.array([1,-0.95,0.5,0.15,-0.2,-0.1])
    channel_coefficients=channel_coefficients/np.linalg.norm(channel_coefficients)
    
    signal_energy=1

    channel_order=len(channel_coefficients)
    noise_variance=signal_energy*np.power(10,-SNR/10)

    input_symbols,basis_symbols=create_2_Pam_symbols(total_num_symbols,signal_energy)
    channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:total_num_symbols]+np.sqrt(noise_variance)*np.random.randn(total_num_symbols)

    
    print_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=20,delay_samples=9,channel_coefficients=channel_coefficients,noise_variance=noise_variance)
    Dfe_filter,p_vec_dfe=create_DFE_filter(channel_coefficients=channel_coefficients,channel_order=channel_order,equaliser_FF_order=15,equaliser_FB_order=5,signal_energy=signal_energy,noise_variance=noise_variance,delay=1)
    

    print("DFE filter is\n",Dfe_filter)
    print("Jmin for DFE is",find_theoretical_Jmin(signal_energy,Dfe_filter,p_vec_dfe))
    #find_optimal_wiener_filter()
    plot_ser_vs_snr(signal_energy=signal_energy,equaliser_order=20,delay_samples=9,channel_coefficients=channel_coefficients,total_num_symbols=total_num_symbols)
    
    # viterbi_ser=np.load("viterbi.npy")
    # plt.plot(np.arange(0,21,2),np.log10(np.maximum(viterbi_ser,1e-10)),marker='o', linewidth=2, 
    #             markersize=8,label="Viterbi")

    plot_ser_vs_snr_dfe(signal_energy=signal_energy,equaliser_ff_order=15,equaliser_fb_order=5,delay_samples=1,channel_coefficients=channel_coefficients,total_num_symbols=total_num_symbols,basis_symbols=basis_symbols)
    
    
if __name__ == "__main__":
    main()