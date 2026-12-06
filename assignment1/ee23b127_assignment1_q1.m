%% Charan Srikkanth - EE23B127 Assignment1-Q1
%% Part a

%functions which I have used for simulation


%This function is used to find the nearest basis present to a given symbol
function nearest_basis_ind=find_nearest_basis_index(recieved_symbol,basis_symbols)
dist=abs(recieved_symbol-basis_symbols);
[min_val,indx]=min(dist);
nearest_basis_ind=indx;
end


%This function is used to simulate probability of error by finding out how
%many symbols are mapped to the wrong constellation
function p_e=get_prob_error(recieved_symbols,transmitted_symbols,basis_symbols)
    num_errors=0;
    for i=1:length(recieved_symbols)
        if find_nearest_basis_index(recieved_symbols(i),basis_symbols)~=find_nearest_basis_index(transmitted_symbols(i),basis_symbols)
            num_errors=num_errors+1;
        end
    end
    p_e=num_errors/length(recieved_symbols);
end


SNR_arr=0:2:14;

QAM16_Pe=zeros(1,8);
QAM4_Pe=zeros(1,8);
bpsk_Pe=zeros(1,8);


for i=1:8   

    Es_Noisevar=10^(SNR_arr(i)/10);
    
    %These are the accurate expressions for probablity of error
    bpsk_Pe(i)=qfunc(sqrt(Es_Noisevar));
    QAM4_Pe(i)=1-(1-qfunc(sqrt(Es_Noisevar)))^2;
    q_16=qfunc(sqrt(Es_Noisevar/5));
    QAM16_Pe(i)=1-(0.25*(1-q_16)^2+0.5*(1-2*q_16)*(1-q_16)+0.25*(1-2*q_16)^2);

end

figure;
plot(SNR_arr,log10(bpsk_Pe),'DisplayName','BPSK', 'LineWidth', 2.2,'Color', [0 0.45 0.74])

hold on;
plot(SNR_arr,log10(QAM4_Pe),'DisplayName','QAM4','LineWidth', 2.2,'Color', [0.85 0.33 0.10])

plot(SNR_arr,log10(QAM16_Pe),'DisplayName','QAM16','LineWidth', 2.2,'Color',[0.47 0.67 0.19])

legend('Location','best');
xlabel('SNR');
ylabel('log10(Probability of Error)')
title('Probability of Error for different modulation schemes with varying SNR')
grid on;
box on;
hold off;

%% Part b   

QAM4_Pe_union_bound=zeros(1,8);
QAM4_Pe_nearest_neighbours_bound=zeros(1,8);
QAM4_Pe_nearest_neighbours_bound_chernoff=zeros(1,8);

%We have Es=2 so d=1

for i=1:8
    Es_Noisevar=10^(SNR_arr(i)/10);
    %Using the fact that Eb=1,Es=no_bits_per_symbol=2
    noise_var=2/Es_Noisevar;
    noise_var_x=noise_var/2;
    QAM4_Pe_union_bound(i)=2*qfunc(1/sqrt(noise_var_x))+qfunc(sqrt(2)/sqrt(noise_var_x));
    QAM4_Pe_nearest_neighbours_bound(i)=2*qfunc(1/sqrt(noise_var_x));
    QAM4_Pe_nearest_neighbours_bound_chernoff(i)=2*exp(-1/(2*noise_var_x));
end

figure;
plot(SNR_arr,log10(QAM4_Pe_nearest_neighbours_bound),'DisplayName','nearest neighbours','LineWidth', 2.2,'Color', [0 0.45 0.74])
hold on;
plot(SNR_arr,log10(QAM4_Pe_union_bound),'DisplayName','Union Bound','LineWidth', 2.2,'Color', [0.85 0.33 0.10])
plot(SNR_arr,log10(QAM4_Pe_nearest_neighbours_bound_chernoff),'DisplayName','Chernoff nearest neighbours','LineWidth', 2.2,'Color', [0.47 0.67 0.19])
plot(SNR_arr,log10(QAM4_Pe),'DisplayName','Accurate','LineWidth', 2.2,'Color',[0.8 0.67 0.19])

legend('Location','best');
xlabel('SNR');
ylabel('log10(Probability of Error)')
title('Probability of Error for different methods for 4QAM')
grid on;
box on;

%% Part c

num_symbols=10^5;
real_uni=rand(1,num_symbols);
imag_uni=rand(1,num_symbols);

%Assuming that Eb=1 so Es=2 so the constellations will be of the form 1+1j
%etc
function qpsk_symbols=create_qpsk_symbols(real_uni,imag_uni)
output=zeros(1,length(real_uni));
    for i=1:length(real_uni)
        if (real_uni(i)>0.5 && imag_uni(i)>0.5)
            output(i)=1+1j;
        elseif (real_uni(i)>0.5 && imag_uni(i)<0.5)
            output(i)=1-1j;
        elseif (real_uni(i)<0.5 && imag_uni(i)>0.5)
            output(i)=-1+1j;
        else 
            output(i)=-1-1j;
        end
    end
qpsk_symbols=output;
end

qpsk_symbols=create_qpsk_symbols(real_uni,imag_uni);
qpsk_generated_pe=zeros(1,8);
for i=1:8
%We know that SNR=Es/noise_var where noise_var is split equally in both
%axes. Es=2.So then we get noise_var_x by given formula
SNR_ratio=10^(SNR_arr(i)/10);
noise_var_x=0.5*(2/SNR_ratio);
noise=sqrt(noise_var_x)*randn(1,num_symbols)+1j*sqrt(noise_var_x)*randn(1,num_symbols);
qpsk_with_awgn=qpsk_symbols+noise;
qpsk_generated_pe(i)=get_prob_error(qpsk_with_awgn,qpsk_symbols,[1+1j,1-1j,-1+1j,-1-1j]);
end

plot(SNR_arr,log10(qpsk_generated_pe),'DisplayName','Generated 4QAM','LineWidth', 2.2,'Color',[0.3 0.27 0.1]);
hold off;

%% Part d

function qam16_symbols=create_16qam_symbols(real_uni,imag_uni)
output=zeros(1,length(real_uni));
r=0;
im=0;
    for i=1:length(real_uni)
        if real_uni(i)<1/4
            r=-3;
        elseif real_uni(i)>=1/4 && real_uni(i)<0.5
            r=-1;
        elseif real_uni(i)>=0.5 && real_uni(i)<0.75
            r=1;
        else 
            r=3;
        end
    
    
        if imag_uni(i)<1/4
            im=-3;
        elseif imag_uni(i)>=1/4 && imag_uni(i)<0.5
            im=-1;
        elseif imag_uni(i)>=0.5 && imag_uni(i)<0.75
            im=1;
        else 
            im=3;
        end
    
        output(i)=r+im*1j;
    end
    qam16_symbols=output;
end

%While generating qam16 symbols I took d=1. We know that Es_avg=10d^2=10.We
%want that Eb=1.So Es_avg we want to be 4(as there are 4bits).Therefore we need to multiply
%with a factor of 0.4.
qam16_symbols=sqrt(0.4)*create_16qam_symbols(real_uni,imag_uni);
qam16_basis=sqrt(0.4)*[(1+1j), (1-1j), (-1+1j), (-1-1j), (1+3j), (1-3j), (-1+3j), (-1-3j), (3+1j), (3-1j), (-3+1j), (-3-1j), (3+3j), (3-3j), (-3+3j), (-3-3j)];
qam16_generated_pe=zeros(1,8);
qam16_generated_nearest_neighbour_pe=zeros(1,8);

for i=1:8
%We know that SNR=Es/noise_var where noise_var is split equally in both
%axes. Es=4.So then we get noise_var_x by given formula
SNR_ratio=10^(SNR_arr(i)/10);
noise_var_x=0.5*(4/SNR_ratio);
noise=sqrt(noise_var_x)*randn(1,num_symbols)+1j*sqrt(noise_var_x)*randn(1,num_symbols);
qam16_with_awgn=qam16_symbols+noise;
qam16_generated_pe(i)=get_prob_error(qam16_with_awgn,qam16_symbols,qam16_basis);

%Finding Pe using nearest neighbours
d=sqrt(0.4);
Q=qfunc(d/sqrt(noise_var_x));
%We know the 4 corner points have 2Q,edge have 3Q and inner points have 4Q.
qam16_generated_nearest_neighbour_pe(i)=(2*Q*4+3*Q*8+4*Q*4)/16;
end


figure;
plot(SNR_arr,log10(qam16_generated_pe),'DisplayName','Generated 16QAM','LineWidth', 2.2,'Color', [0 0.45 0.74])
hold on;
plot(SNR_arr,log10(qam16_generated_nearest_neighbour_pe),'DisplayName','Nearest neigbour','LineWidth', 2.2,'Color', [0.85 0.33 0.10])
plot(SNR_arr,log10(QAM16_Pe),'DisplayName','QAM16','LineWidth', 2.2,'Color',[0.47 0.67 0.19])

legend('Location','best');
xlabel('SNR');
ylabel('log10(Probability of Error)')
title('Probability of Error for different methods for 16QAM')
grid on;
box on;
