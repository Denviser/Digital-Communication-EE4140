%% Charan Srikkanth - EE23B127 Assignment1-Q2
%% Part a and b

T=1;
N=32;
upsample_factor=4;
%Generating bits
%I_k=[0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0];
I_k=2*randi(2,1,32)-3;
%upsampling I_k
upsample_I_k=zeros(1,upsample_factor*N);
for i=1:N
    upsample_I_k(4*i-3)=I_k(i);
end


beta=0;
L=2; %number of symbol durations

%Creating first filter with L
time=-L*T:T/upsample_factor:L*T;
root_raised_cosine_filter=sinc(time)*(cos(pi*beta*time)/(1-4*(beta.^2)*(time.^2)));
symbols=conv(upsample_I_k,root_raised_cosine_filter);
%Removing the initial indices  and final indexes which correspond to when the filter is not within the symbols.
length_indices_remove=(length(root_raised_cosine_filter)-1)/2;
symbols=symbols((length_indices_remove+1:end-length_indices_remove));


%Creating second filter with 2*L
time_second=-2*L*T:T/upsample_factor:2*L*T;
root_r_cosine_long=sinc(time_second)*(cos(pi*beta*time_second)/(1-4*(beta.^2)*(time_second.^2)));
%As the zero time of root raised is not at zero index t=0 
%So t=0 starts from half the samples of time.
symbols_sec=conv(upsample_I_k,root_r_cosine_long);
length_indices_remove=(length(root_r_cosine_long)-1)/2;
symbols_sec=symbols_sec((length_indices_remove+1:end-length_indices_remove));


time_axis=0:T/upsample_factor:(length(symbols)-1)*T/upsample_factor;
disp(length(time_axis));

figure;
plot(time_axis,symbols,'DisplayName','L=2','Color', [0.85 0.33 0.10],'LineWidth', 2.2);

hold on;


plot(time_axis,symbols_sec,'DisplayName','L=4','LineWidth', 2.2, 'Color', [0 0.45 0.74]);

legend('Location','best');
xlabel('time');
ylabel('magnitude')
title('Pulse shaping with Raised cosine for BPSK')


grid on;
box on;

hold off;

%% Part c
upsample_factor=8;
L=4;
T=1;
N=32;
I_k=2*randi(2,1,32)-3;
%I_k=[0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0,0,1,1,0];
upsample_I_k=zeros(1,upsample_factor*N);
for i=1:N
    upsample_I_k(8*i-7)=I_k(i);
end

time=-L*T:T/upsample_factor:L*T;

number_of_indexes_remove=L*upsampling_factor;

%Creating beta=0 RC filter
rc_beta_0=sinc(time);
symbols_beta_0=conv(upsample_I_k,rc_beta_0);
symbols_beta_0=symbols_beta_0(number_of_indexes_remove+1:end-number_of_indexes_remove);

beta=0.5;
rc_beta_half=sinc(time).*(cos(pi*beta*time)./(1-4*(beta^2)*(time.^2)));

%Checking for any infinity and correcting it with the limit
for i=1:length(rc_beta_half)
    if rc_beta_half(i)>100
        rc_beta_half(i)=sinc(time(i))*pi/4;
    end
end

symbols_beta_half=conv(upsample_I_k,rc_beta_half);
symbols_beta_half=symbols_beta_half(number_of_indexes_remove+1:end-number_of_indexes_remove);

beta=1;
rrc_beta_1=sinc(time).*(cos(pi*beta*time)./(1-4*(beta^2)*(time.^2)));

%Checking for any infinity and correcting it with the limit
for i=1:length(rrc_beta_1)
    if rrc_beta_1(i)>100
        rrc_beta_1(i)=sinc(time(i))*pi/4;
    end
end

symbols_beta_1=conv(upsample_I_k,rrc_beta_1);
symbols_beta_1=symbols_beta_1(number_of_indexes_remove+1:end-number_of_indexes_remove);
%Making the time axis with steps of Ts and number of points =
%N*upsmapliing_factor
time_axis=0:T/upsample_factor:(length(symbols_beta_1)-1)*T/upsample_factor;


figure;

plot(time_axis, symbols_beta_0, 'LineWidth', 2.2, 'DisplayName', '\beta = 0', 'Color', [0 0.45 0.74]);
hold on;
plot(time_axis, symbols_beta_half, 'LineWidth', 2.2, 'DisplayName', '\beta = 0.5', 'Color', [0.85 0.33 0.10]);
plot(time_axis, symbols_beta_1, 'LineWidth', 2.2, 'DisplayName', '\beta = 1', 'Color', [0.47 0.67 0.19]);

grid on;
box on;


legend('Location','best');
xlabel('time');
ylabel('magnitude')
title('Pulse shaping with Raised cosine for BPSK for various beta values')
hold off;

%% Part d
N=1024;
upsampling_factor=8;
L=4;
beta=0.5;
time=-L*T:T/upsample_factor:L*T;
fs=upsampling_factor/T;

rc_filter=sinc(time).*(cos(pi*beta*time)./(1-4*(beta^2)*(time.^2)));
for i=1:length(rrc_beta_1)
if rc_filter(i)>100
    rc_filter(i)=sinc(time(i))*pi/4;
end
end

number_of_indexes_remove=(length(rc_filter)-1)/2;

pulse_shape_psd=0;


for ind=1:100
    I_k=2*randi(2,1,N)-3;
    upsample_I_k=zeros(1,upsample_factor*N);
    for i=1:N
        upsample_I_k(8*i-7)=I_k(i);
    end
    
    
    pulse_shaped_output=conv(rc_filter,upsample_I_k);
    pulse_shaped_output=pulse_shaped_output(number_of_indexes_remove+1:end-number_of_indexes_remove);
    
    %Dividing by fs*8096 as that gives appropriate psd
    pulse_shape_psd=pulse_shape_psd+(1/(fs*N*upsampling_factor)).*abs(fftshift(fft(pulse_shaped_output))).^2;
end

pulse_shape_psd=pulse_shape_psd/100;

figure;
        
freq_axis=-fs/2:fs/(upsampling_factor*N):fs/2-fs/(upsampling_factor*N);
plot(freq_axis,10*log10(pulse_shape_psd), 'LineWidth', 2.2, 'Color', [0 0.45 0.74]);

xlabel('Freq in Hz');
ylabel('Power/Frequency (Hz) in dB')
title('Power Spectral Density of pulse shaped bits')
grid on;
box on;
