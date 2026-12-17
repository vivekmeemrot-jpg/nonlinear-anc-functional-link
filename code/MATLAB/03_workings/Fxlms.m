clear;
clc;
close all;

T = 1000;

% Here is the sketch of the system. 
%
%              +-----------+                       +   
% x(k) ---+--->|   P(z)    |--yp(k)----------------> sum --+---> e(k)
%         |    +-----------+                          ^-   |
%         |                                           |    |
%         |        \                                ys(k)  |     
%         |    +-----------+          +-----------+   |    |
%         +--->|   C(z)    |--yw(k)-->|   S(z)    |---+    |
%         |    +-----------+          +-----------+        |
%         |            \                                   |
%         |             \----------------\                 |
%         |                               \                |
%         |    +-----------+          +-----------+        |
%         +--->|   Sh(z)   |--xs(k)-->|    LMS    |<-------+
%              +-----------+          +-----------+        
% 
% I used FIR filter to model P(z), C(z), S(z), and Sh(z).
% 
% Imagine that the noise x(k) is propagating from the source to the sensor,
% through the fluid medium P(z). The sensor measures the arriving noise as 
% yp(k). 
%
% To reduce noise, we generate another 'noise' yw(k) using the controller 
% C(z). We hope that it destructively interferes x(k). It means that the 
% controller has to be a model of the propagation medium P(z). Least mean 
% square algorithm is applied to adjust the controller coefficient/weight.
%
% However, there is also fluid medium S(z) that stay between the actuator 
% and sensor. We called it the secondary propagation path. So, to make the 
% solusion right, we need to compensate the adjustment process using Sh(z), 
% which is an estimate of S(z).

% Set simulation duration (normalized) 
clear
T=1000; 
% We do not know P(z) and S(z) in reality.
Pw=[0.01 0.25 0.5 1 0.5 0.25 0.01]; % FIR coefficients of primary paths
Sw=Pw*0.25;
% Remember that the first task is to estimate S(z). So, we can generate a
% white noise signal,
x_iden=randn(1,T);
% send it to the actuator, and measure it at the sensor position, 
y_iden=filter(Sw, 1, x_iden);
% Then, start the identification process
Shx=zeros(1,16);     % memory of the estimated secondary path
Shw=zeros(1,16);     % coefficients of secondary path
e_iden=zeros(1,T);   % checking error for all samples
% and apply least mean square algorithm
mu=0.1;                         % learning rate
for k=1:T,                      % discrete time k
    Shx=[x_iden(k) Shx(1:15)];  % update the state
    Shy=sum(Shx.*Shw);	        % calculate output of Sh(z)
    e_iden(k)=y_iden(k)-Shy;    % calculate error         
    Shw=Shw+mu*e_iden(k)*Shx;   % adjust the weight
end
% Lets check the result
subplot(2,1,1)
plot([1:T], e_iden)
ylabel('Amplitude');
xlabel('Discrete time k');
legend('Identification error');
subplot(2,1,2)
stem(Sw) 
hold on 
stem(Shw, 'r*')
ylabel('Amplitude');
xlabel('Numbering of filter tap');
legend('Coefficients of S(z)', 'Coefficients of Sh(z)')
% The second task is the active control itself. Again, we need to simulate 
% the actual condition. In practice, it should be an iterative process of
% 'measure', 'control', and 'adjust'; sample by sample. Now, let's generate 
% the noise: 
X=randn(1,T);
% and measure the arriving noise at the sensor position,
Yd=filter(Pw, 1, X);
  
% Initiate the system,
Cx=zeros(1,16);       % Memory for the controller
Cw=zeros(1,16);       % coeficients of the controller
Sx=zeros(size(Sw));   % the dummy state for the secondary path
e_cont=zeros(1,T);    % data buffer for the control error
Xhx=zeros(1,16);      % the state of the filtered x(k)
% and apply the FxLMS algorithm
mu=0.1;                            % learning rate
for k=1:T                          % discrete time k
    Cx=[X(k) Cx(1:15)];            % update the controller state    
    Cy=sum(Cx.*Cw);                % calculate the controller output	
    Sx=[Cy Sx(1:length(Sx)-1)];    % propagate to secondary path
    Sy=sum(Sx.*Sw);
    e_cont(k)=Yd(k)-Sy;   % measure the error
    Shx=[X(k) Shx(1:15)];          % update the state of Sh(z)
    Shy=sum(Shx.*Shw);
    Xhx=[Shy Xhx(1:15)]; % calculate the filtered x(k)
    Cw=Cw+mu*e_cont(k)*Xhx;        % adjust the controller weight
end


% Mean-square error
MSE = mean(e_cont.^2);

% Noise power before control
P_before = mean(Yd.^2);

% Noise power after control
P_after = mean(e_cont.^2);

% Noise attenuation in dB
attenuation_dB = 10*log10(P_before/P_after);

fprintf('MSE = %.6f\n', MSE);
fprintf('Noise attenuation = %.2f dB\n', attenuation_dB);

% Report the result

figure
subplot(2,1,1)
plot(1:T, e_cont)
ylabel('Amplitude');
xlabel('Discrete time k');
legend('Noise residue');

subplot(2,1,2)
plot(1:T, Yd)
hold on
plot(1:T, Yd-e_cont, 'r:')
ylabel('Amplitude');
xlabel('Discrete time k');
legend('Noise signal', 'Control signal');

% Calculate MSE
MSE = zeros(1,T);

for k = 1:T
    MSE(k) = mean(e_cont(1:k).^2);
end

% Plot MSE
figure
semilogy(1:T, MSE, 'LineWidth', 1.5);
grid on
xlabel('Discrete time k');
ylabel('MSE');
title('MSE Convergence of FxLMS');

% Final MSE
fprintf('Final MSE = %.6f\n', MSE(end));

% Attenuation
attenuation_dB = 10*log10(sum(Yd.^2)/sum(e_cont.^2));
fprintf('Noise attenuation = %.2f dB\n', attenuation_dB);