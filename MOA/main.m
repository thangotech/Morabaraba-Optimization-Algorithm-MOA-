%_________________________________________________________________________%
%  Morabaraba Optimization Algorithm (MOA)                                %
%  Source code demo version 1.0                                           %
%_________________________________________________________________________%
%
%  Developed in MATLAB R2025a
%
%  Author and programmer: Bonginkosi A. Thango
%                         University of Johannesburg, South Africa
%
%  e-Mail: bonginkosit@uj.ac.za; thangotech@gmail.com
%_________________________________________________________________________%
%
%  Please refer to the main paper:
%  Bonginkosi A. Thango,
%  Morabaraba Optimization Algorithm: A novel socio-game-inspired
%  meta-heuristic for global optimization,
%  Mathematics, 2026.
%_________________________________________________________________________%
%
%  This demo runs MOA on a selected benchmark function from
%  Get_Functions_details.m (F1-F50) and plots the convergence curve.
%
%  You can simply define your own objective function instead, e.g.:
%      fobj = @(x) sum(x.^2);  lb = -100;  ub = 100;  dim = 50;
%_________________________________________________________________________%

clear all %#ok<CLALL>
close all
clc

N = 30;                 % Number of search agents (players)

Function_name = 'F1';   % Name of the test function (F1-F50)

T = 500;                % Maximum number of iterations

% Load details of the selected benchmark function
[lb, ub, dim, fobj] = Get_Functions_details(Function_name);

[BestScore, BestPosition, Convergence_curve] = MOA(N, T, lb, ub, dim, fobj);

% Draw objective space
figure,
hold on
semilogy(Convergence_curve, 'Color', 'b', 'LineWidth', 4);
title('Convergence curve')
xlabel('Iteration');
ylabel('Best fitness obtained so far');
axis tight
grid off
box on
legend('MOA')

display(['The best location of MOA is: ', num2str(BestPosition)]);
display(['The best fitness of MOA is: ', num2str(BestScore)]);
