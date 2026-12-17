
%%% LMS comparison of four trigonometric functional link filters (P = 2)
%%%   1) TFLN               per tap: [x, sin(pi k x), cos(pi k x)]
%%%   2) TFLN, cos -> |sin| per tap: [x, sin(pi k x), |sin(pi k x)|]
%%%   3) Split TFLN         per tap: TFLN terms routed to x > 0 or x <= 0 half
%%%   4) Even-odd TFLN      per tap: [x, |x|, sin(pi k x), cos(pi k x),
%%%                                   |sin(pi k x)|, sgn(x)(1 - cos(pi k x))]
%%%   (k = 1..P, plus one bias weight for every filter)
%%%
%%% Why the even-odd terms:
%%%   any function = odd part + even part. For the sigmoid system:
%%%   - even part has a V-shaped corner at 0        -> |x|, |sin(pi k x)|
%%%   - odd part has a jump in CURVATURE at 0       -> sgn(x)(1 - cos(pi k x))
%%%     (continuous, odd, behaves like (pi k)^2/2 * x|x| near 0)
%%%   - smooth odd / even parts                     -> x, sin, cos
%%%
%%% EQUAL NUMBER OF WEIGHTS (P = 2):
%%%   TFLN, cos->|sin|  : 5 terms/tap,  N = 10 -> 1 + 5*10  = 51 weights
%%%   Split, even-odd   : 10 terms/tap, N = 5  -> 1 + 10*5  = 51 weights
%%%
%%% Unknown system: asymmetric sigmoid soft clipping (loudspeaker model)
%%% Noise: awgn, SNR_dB relative to the measured system output power
%%% Update: LMS for all filters (w <- w + mu*e*u)
%%% Requires the Communications Toolbox (awgn).
clc;
clear all;
close all;

%% Experiment settings
no_of_independent_trials = 10;
no_of_inputs = 100000;
SNR_dB = 50;

%% Filter settings
P      = 2;          % expansion order (same for all filters)
N_5    = 10;         % taps for 5-terms-per-tap filters (TFLN, cos->|sin|)
N_10   = 5;          % taps for 10-terms-per-tap filters (split, even-odd)
mu     = 0.01;       % LMS step size (same for all filters)

M_tfln  = (2*P + 1)*N_5 + 1;        % 51
M_abs   = (2*P + 1)*N_5 + 1;        % 51
M_split = 2*(2*P + 1)*N_10 + 1;     % 51
M_eo    = (4*P + 2)*N_10 + 1;       % 51

names = {'TFLN', 'TFLN, cos \rightarrow |sin|', 'Split TFLN', 'Even-odd TFLN'};
names_txt = {'TFLN', 'TFLN, cos -> |sin|', 'Split TFLN', 'Even-odd TFLN'};
taps  = [N_5, N_5, N_10, N_10];
wts   = [M_tfln, M_abs, M_split, M_eo];
cols  = [0.00 0.45 0.74;      % blue
         0.85 0.33 0.10;      % orange
         0.47 0.67 0.19;      % green
         0.64 0.08 0.18];     % dark red

%% Storage
mse_acc     = zeros(4, no_of_inputs);
noise_floor = 0;

%% Monte Carlo simulation
for itr = 1:no_of_independent_trials

    clc;
    fprintf('Independent Trial No: %d of %d\n', itr, no_of_independent_trials);
    rng(itr);

    %% Input and unknown system: asymmetric sigmoid soft clipping
    input = rand(1, no_of_inputs) - 0.5;
    q   = 1.5*input - 0.3*input.^2;
    rho = 0.5*ones(size(q));  rho(q > 0) = 4;
    p   = 2*((1 ./ (1 + exp(-rho.*q))) - 0.5);
    d_all = awgn(p, SNR_dB, 'measured');
    noise_floor = noise_floor + mean((d_all - p).^2) / no_of_independent_trials;

    %% Initialisation
    w1 = zeros(1, M_tfln);   b1 = zeros(1, N_5);    % TFLN
    w2 = zeros(1, M_abs);    b2 = zeros(1, N_5);    % cos -> |sin|
    w3 = zeros(1, M_split);  b3 = zeros(1, N_10);   % split TFLN
    w4 = zeros(1, M_eo);     b4 = zeros(1, N_10);   % even-odd TFLN

    e2 = zeros(4, no_of_inputs);

    for i = 1:no_of_inputs
        d = d_all(i);

        %% ================= 1) TFLN =================
        b1 = [input(i) b1(1:end-1)];
        S = [];  C = [];
        for k = 1:P
            S = [S, sin(pi*k*b1)];
            C = [C, cos(pi*k*b1)];
        end
        u = [1, b1, S, C];
        e = d - w1*u';
        w1 = w1 + mu*e*u;
        e2(1, i) = e^2;

        %% ================= 2) TFLN, cos -> |sin| =================
        b2 = [input(i) b2(1:end-1)];
        S = [];
        for k = 1:P
            S = [S, sin(pi*k*b2)];
        end
        u = [1, b2, S, abs(S)];
        e = d - w2*u';
        w2 = w2 + mu*e*u;
        e2(2, i) = e^2;

        %% ================= 3) Split TFLN =================
        b3 = [input(i) b3(1:end-1)];
        S = [];  C = [];
        for k = 1:P
            S = [S, sin(pi*k*b3)];
            C = [C, cos(pi*k*b3)];
        end
        phi   = [b3, S, C];                                % TFLN terms (no bias)
        m_pos = repmat(double(b3 > 0), 1, 2*P + 1);        % per-term masks
        u = [1, phi.*m_pos, phi.*(1 - m_pos)];
        e = d - w3*u';
        w3 = w3 + mu*e*u;
        e2(3, i) = e^2;

        %% ================= 4) Even-odd TFLN =================
        b4 = [input(i) b4(1:end-1)];
        S = [];  C = [];
        for k = 1:P
            S = [S, sin(pi*k*b4)];
            C = [C, cos(pi*k*b4)];
        end
        sg = repmat(sign(b4), 1, P);                       % sgn(x) for every k
        u = [1, b4, abs(b4), S, C, abs(S), sg.*(1 - C)];
        e = d - w4*u';
        w4 = w4 + mu*e*u;
        e2(4, i) = e^2;
    end

    mse_acc = mse_acc + e2 / no_of_independent_trials;
end

%% Smoothing (moving average of length 200)
disp('Please Wait! Smoothing Operation is Going On...')
L = 200;
h = (1/L)*ones(1, L);
curves = zeros(4, no_of_inputs);
for f = 1:4
    curves(f, :) = 10*log10(filter(h, 1, mse_acc(f, :)));
end

%% Figure: learning curves with the noise floor
figure('Units', 'normalized', 'Position', [0.08 0.15 0.8 0.6]);
for f = 1:4
    plot(curves(f, :), 'Color', cols(f, :), 'LineWidth', 1.3); hold on;
end
yline(10*log10(noise_floor), 'k--', 'Noise floor', 'LineWidth', 1, ...
      'LabelHorizontalAlignment', 'left');
xlabel('Iterations'); ylabel('MSE (dB)'); grid on;
leg = arrayfun(@(f) sprintf('%s (N = %d, %d weights)', names{f}, taps(f), wts(f)), ...
               1:4, 'UniformOutput', false);
legend([leg, {'Noise floor'}], 'Location', 'eastoutside', 'FontSize', 9);
title(sprintf('Sigmoid system, P = %d, LMS (\\mu = %g), %d dB SNR', P, mu, SNR_dB));

%% Steady-state MSE over the last 1000 iterations
fprintf('\nSigmoid system, P = %d, LMS mu = %g, %d dB SNR, %d trials\n', ...
        P, mu, SNR_dB, no_of_independent_trials);
fprintf('Noise floor: %.2f dB\n', 10*log10(noise_floor));
fprintf('%-22s %5s %8s %12s\n', 'Filter', 'Taps', 'Weights', 'MSE (dB)');
for f = 1:4
    fprintf('%-22s %5d %8d %12.2f\n', names_txt{f}, taps(f), wts(f), ...
            10*log10(mean(mse_acc(f, end-999:end))));
end