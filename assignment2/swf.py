import numpy as np
import matplotlib.pyplot as plt

def create_4_Pam_symbols(total_num_symbols,average_energy):
    output_symbols=np.zeros(total_num_symbols)
    scaling_factor_energy=average_energy/5 #As the average energy for 4PAM is 5
    for i in range(total_num_symbols):
        r=np.random.rand()
        if r<0.25:
            output_symbols[i]=-3
        elif r>=0.25 and r<0.5:
            output_symbols[i]=-1
        elif r>=0.5 and r<0.75:
            output_symbols[i]=1
        else:
            output_symbols[i]=3
    return output_symbols*np.sqrt(scaling_factor_energy),np.array([-3,-1,1,3])*np.sqrt(scaling_factor_energy)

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

def find_mse(input_symbols,equalised_symbols):
    return np.mean(np.power(np.abs(input_symbols-equalised_symbols),2))

def find_theoretical_Jmin(signal_energy,wiener_filter,p_vec):
    return signal_energy-np.matmul(np.transpose(p_vec),wiener_filter)

def find_optimal_N_delta(signal_energy,channel_coefficients,noise_variance):
    current_J_min=1e5 #Some large number
    optimal_N=0
    optimal_delay=0
    for equaliser_order in range(50,100):
        for delay_samples in range(equaliser_order//2-25,equaliser_order//2+25):
            R_mat=create_R_matrix(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,noise_variance)
            P_vec=create_P_vector(channel_coefficients,len(channel_coefficients),equaliser_order,signal_energy,delay_samples)
            stastical_wiener_filter=np.linalg.solve(R_mat,P_vec)
            J_min=find_theoretical_Jmin(signal_energy,stastical_wiener_filter,P_vec)
            if J_min<current_J_min:
                current_J_min=J_min
                optimal_N=equaliser_order
                optimal_delay=delay_samples
            #print(f"Theoretical Jmin for delay={delay_samples} and N={equaliser_order} is {find_theoretical_Jmin(signal_energy,stastical_wiener_filter,P_vec)}")
    return optimal_N,optimal_delay,current_J_min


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
    input_symbols,basis_symbols=create_4_Pam_symbols(total_num_symbols,signal_energy)
    for SNR in range(0,21,2):
        noise_variance=signal_energy*np.power(10,-SNR/10)
        channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:len(input_symbols)]+np.sqrt(noise_variance)*np.random.randn(len(input_symbols))
        wiener_filter=find_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=equaliser_order,delay_samples=delay_samples,channel_coefficients=channel_coefficients,noise_variance=noise_variance)
        wiener_filter_flattened=np.squeeze(wiener_filter)
        equalised_symbols=np.convolve(channel_output_symbols,wiener_filter_flattened,mode="full")[:len(channel_output_symbols)]
        ser_array[SNR//2]=find_P_symbol_error(input_symbols,equalised_symbols,basis_symbols,delay=delay_samples)
    
    plt.plot(SNR_array,np.log10(np.maximum(ser_array,1e-10)),marker='o', linewidth=2, 
                markersize=8,label="Theoretical")
    plt.title("Symbol Error Rate (SER) vs SNR for 4-PAM with SWF",fontsize=14, fontweight='bold')
    
    plt.xlabel('10 log₁₀(SNR) [dB]', fontsize=13, fontweight='bold')
    plt.ylabel('log₁₀(SER)', fontsize=13, fontweight='bold')
    #plt.show()

def plot_ser_vs_snr_time_averaged(signal_energy,equaliser_order,delay_samples,channel_coefficients,total_num_symbols,num_samples_averaged):
    SNR_array=np.arange(0,21,2)
    ser_array=np.zeros(len(SNR_array))
    input_symbols,basis_symbols=create_4_Pam_symbols(total_num_symbols,signal_energy)
    for SNR in range(0,21,2):
        noise_variance=signal_energy*np.power(10,-SNR/10)
        channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:len(input_symbols)]+np.sqrt(noise_variance)*np.random.randn(len(input_symbols))
        time_averaged_wf,_=create_time_averaged_wiener_filter(channel_output_symbols=channel_output_symbols,equaliser_order=equaliser_order,delay_samples=delay_samples,num_samples_for_average=num_samples_averaged,transmitted_symbols=input_symbols)
        wiener_filter_flattened=np.squeeze(time_averaged_wf)
        equalised_symbols=np.convolve(channel_output_symbols,wiener_filter_flattened,mode="full")[:len(channel_output_symbols)]
        ser_array[SNR//2]=find_P_symbol_error(input_symbols,equalised_symbols,basis_symbols,delay=delay_samples)
    
    plt.plot(SNR_array,np.log10(np.maximum(ser_array,1e-10)),marker='o', linewidth=2, 
                markersize=8,label="Time-averaged SWF")
    plt.legend(fontsize=11, loc='best')
    plt.grid(True, alpha=0.3, linestyle='--')
    plt.tight_layout()

    plt.show()

def create_time_averaged_R(channel_output_symbols,equaliser_order,num_samples_for_average,delay_samples):
    R_vect=np.zeros((equaliser_order,equaliser_order))
    #I am adding 200 samples at the beginning and at the end to avoid boundary effects
    for i in range(equaliser_order+200+delay_samples,equaliser_order+num_samples_for_average+200+delay_samples):
        y_k=np.array([channel_output_symbols[i-k] for k in range(equaliser_order)])
        y_k=np.reshape(y_k,(equaliser_order,1))
        R_vect+=np.matmul(y_k,y_k.T)
    
    R_vect=R_vect/num_samples_for_average
    return R_vect

def create_time_averaged_P_vector(channel_output_symbols,equaliser_order,delay_samples,num_samples_for_average,transmitted_symbols):
    P_vect=np.zeros((equaliser_order,1))
    #I am adding 200 samples at the beginning and at the end to avoid boundary effects
    for i in range(equaliser_order+delay_samples+200,equaliser_order+num_samples_for_average+delay_samples+200):
        y_k=np.array([channel_output_symbols[i-k] for k in range(equaliser_order)])
        y_k=np.reshape(y_k,(equaliser_order,1))
        P_vect+=y_k*transmitted_symbols[i-delay_samples]
    P_vect=P_vect/num_samples_for_average
    return P_vect
    
def create_time_averaged_wiener_filter(channel_output_symbols,equaliser_order,delay_samples,num_samples_for_average,transmitted_symbols):
    R_vect=create_time_averaged_R(channel_output_symbols,equaliser_order,num_samples_for_average,delay_samples)
    P_vect=create_time_averaged_P_vector(channel_output_symbols,equaliser_order,delay_samples,num_samples_for_average,transmitted_symbols)
    return np.linalg.solve(R_vect,P_vect),P_vect

def main():
    total_num_symbols=50000
    SNR=10
    channel_coefficients=np.array([0.8,-1,0.6])

    print("C is",np.linalg.norm(channel_coefficients))
    channel_coefficients=channel_coefficients/np.linalg.norm(channel_coefficients)
    
    signal_energy=1

    channel_order=len(channel_coefficients)
    noise_variance_snr10=signal_energy*np.power(10,-10/10)

    noise_var_snr15=signal_energy*np.power(10,-15/10) 
    input_symbols,basis_symbols=create_4_Pam_symbols(total_num_symbols,signal_energy)
    channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:total_num_symbols]+np.sqrt(noise_variance_snr10)*np.random.randn(total_num_symbols)

    
    print_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=3,delay_samples=0,channel_coefficients=channel_coefficients,noise_variance=noise_variance_snr10)
    print_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=10,delay_samples=0,channel_coefficients=channel_coefficients,noise_variance=noise_variance_snr10)
    print_optimal_wiener_filter(signal_energy=signal_energy,equaliser_order=10,delay_samples=5,channel_coefficients=channel_coefficients,noise_variance=noise_variance_snr10)
    optimal_N,optimal_delay,current_J_min=find_optimal_N_delta(signal_energy,channel_coefficients,noise_var_snr15)
    
    print("The optimal N is",optimal_N,"and the optimal delay is",optimal_delay,"The Jmin for this configuration is",current_J_min)

    
    plot_ser_vs_snr(signal_energy=signal_energy,equaliser_order=optimal_N,delay_samples=optimal_delay,channel_coefficients=channel_coefficients,total_num_symbols=total_num_symbols)
    #Part a7
    plot_ser_vs_snr_time_averaged(signal_energy=signal_energy,equaliser_order=optimal_N,delay_samples=optimal_delay,channel_coefficients=channel_coefficients,total_num_symbols=total_num_symbols,num_samples_averaged=500)
    
    
    SNR=10
    noise_variance=signal_energy*np.power(10,-SNR/10)
    channel_output_symbols=np.convolve(input_symbols,channel_coefficients,mode="full")[:total_num_symbols]+np.sqrt(noise_variance)*np.random.randn(total_num_symbols)

    tawf1,p_vec_time_avg1=create_time_averaged_wiener_filter(channel_output_symbols,equaliser_order=10,delay_samples=5,num_samples_for_average=20,transmitted_symbols=input_symbols)
    tawf2,p_vec_time_avg2=create_time_averaged_wiener_filter(channel_output_symbols,equaliser_order=10,delay_samples=5,num_samples_for_average=100,transmitted_symbols=input_symbols)
    tawf3,p_vec_time_avg3=create_time_averaged_wiener_filter(channel_output_symbols,equaliser_order=10,delay_samples=5,num_samples_for_average=500,transmitted_symbols=input_symbols)
    #print("The time averaged wiener filter is",tawf1)
    print("Jmin for time averaged wiener filter for P=20 is",find_theoretical_Jmin(signal_energy,tawf1,p_vec_time_avg1))
    print("Jmin for time averaged wiener filter for P=100 is",find_theoretical_Jmin(signal_energy,tawf2,p_vec_time_avg2))
    print("Jmin for time averaged wiener filter for P=500 is",find_theoretical_Jmin(signal_energy,tawf3,p_vec_time_avg3))

    
if __name__ == "__main__":
    main()