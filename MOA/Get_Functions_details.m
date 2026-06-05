%_________________________________________________________________________%
%  Morabaraba Optimization Algorithm (MOA)                                %
%  Source code demo version 1.0                                           %
%                                                                          %
%  Get_Functions_details.m - Benchmark function library F1-F50            %
%                                                                          %
%  Classical unimodal (F1-F25) and multimodal / fixed-dimension           %
%  (F26-F50) test functions widely used for benchmarking global           %
%  optimization algorithms. lb is the lower bound, ub is the upper        %
%  bound, dim is the number of variables, and fobj is the objective       %
%  function handle.                                                        %
%                                                                          %
%  Author and programmer: Bonginkosi A. Thango                            %
%                         University of Johannesburg, South Africa        %
%  e-Mail: bonginkosit@uj.ac.za; thangotech@gmail.com                                           %
%                                                                          %
%  Please refer to the main paper:                                        %
%  Bonginkosi A. Thango,                                                  %
%  Morabaraba Optimization Algorithm: A novel socio-game-inspired         %
%  meta-heuristic for global optimization, Mathematics, 2026.       %
%_________________________________________________________________________%

function [lb, ub, dim, fobj] = Get_Functions_details(F)
switch F

  %% UNIMODAL F1-F7 =====================================================
  case 'F1'
    lb=-100; ub=100; dim=50;
    fobj=@(x) sum(x.^2);

  case 'F2'
    lb=-10; ub=10; dim=50;
    fobj=@(x) sum(abs(x)) + prod(abs(x));

  case 'F3'
    lb=-100; ub=100; dim=50;
    fobj=@(x) sum(arrayfun(@(i)sum(x(1:i))^2, 1:numel(x)));

  case 'F4'
    lb=-100; ub=100; dim=50;
    fobj=@(x) max(abs(x));

  case 'F5'
    lb=-30; ub=30; dim=50;
    fobj=@(x) sum(100*(x(2:end)-x(1:end-1).^2).^2 + (x(1:end-1)-1).^2);

  case 'F6'
    lb=-100; ub=100; dim=50;
    fobj=@(x) sum(floor(abs(x+0.5)).^2);

  case 'F7'   % Stepint: 25 + sum(floor(xi)), global min = 25 - 6*dim at xi = -5.12
    lb=-5.12; ub=5.12; dim=50;
    fobj=@(x) 25 + sum(floor(x));

  %% MULTIMODAL F8-F13 ===================================================
  case 'F8'
    lb=-500; ub=500; dim=50;
    fobj=@(x) sum(-x.*sin(sqrt(abs(x))));

  case 'F9'
    lb=-5.12; ub=5.12; dim=50;
    fobj=@(x) sum(x.^2 - 10*cos(2*pi*x) + 10);

  case 'F10'
    lb=-32; ub=32; dim=50;
    fobj=@(x) -20*exp(-0.2*sqrt(sum(x.^2)/numel(x))) ...
              - exp(sum(cos(2*pi*x))/numel(x)) + 20 + exp(1);

  case 'F11'
    lb=-600; ub=600; dim=50;
    fobj=@(x) sum(x.^2)/4000 - prod(cos(x./sqrt(1:numel(x)))) + 1;

  case 'F12'
    lb=-50; ub=50; dim=50;
    fobj=@F12_func;

  case 'F13'
    lb=-50; ub=50; dim=50;
    fobj=@F13_func;

  %% FIXED-DIMENSION F14-F23 =============================================
  case 'F14'
    lb=-65.536; ub=65.536; dim=2;
    fobj=@F14_func;

  case 'F15'
    lb=-5; ub=5; dim=4;
    fobj=@F15_func;

  case 'F16'
    lb=-5; ub=5; dim=2;
    fobj=@(x) 4*x(1)^2 - 2.1*x(1)^4 + x(1)^6/3 + x(1)*x(2) - 4*x(2)^2 + 4*x(2)^4;

  case 'F17'
    lb=-5; ub=10; dim=2;
    fobj=@(x) (x(2)-(5.1/(4*pi^2))*x(1)^2+(5/pi)*x(1)-6)^2 ...
              + 10*(1-1/(8*pi))*cos(x(1)) + 10;

  case 'F18'
    lb=-2; ub=2; dim=2;
    fobj=@(x) (1+(x(1)+x(2)+1)^2*(19-14*x(1)+3*x(1)^2-14*x(2)+6*x(1)*x(2)+3*x(2)^2)) ...
             *(30+(2*x(1)-3*x(2))^2*(18-32*x(1)+12*x(1)^2+48*x(2)-36*x(1)*x(2)+27*x(2)^2));

  case 'F19'   % Hartman 3  — global min = -3.8628
    lb=0; ub=1; dim=3;
    fobj=@F19_func;

  case 'F20'   % Hartman 6  — global min = -3.32237
    lb=0; ub=1; dim=6;
    fobj=@F20_func;

  case 'F21'
    lb=0; ub=10; dim=4;
    fobj=@(x) F_shekel(x,5);

  case 'F22'
    lb=0; ub=10; dim=4;
    fobj=@(x) F_shekel(x,7);

  case 'F23'
    lb=0; ub=10; dim=4;
    fobj=@(x) F_shekel(x,10);

  %% UNIMODAL FIXED-DIMENSION F24-F25 ====================================
  case 'F24'   % Wayburn Seader 3 — Fmin=19.11
    % bounds [0,10] prevent x1^3 from going deeply negative
    lb=0; ub=10; dim=2;
    fobj=@(x) (2*x(1)^3/3 - 8*x(1)^2 + 33*x(1) - x(1)*x(2) + 5) ...
              + (x(1)-4)^2 + (x(2)-5)^2 - 4;

  case 'F25'   % Leon
    lb=-1.2; ub=1.2; dim=2;
    fobj=@(x) 100*(x(2)-x(1)^2)^2 + (1-x(1))^2;

  %% MULTIMODAL F26-F50 ===================================================
  case 'F26'   % Schwefel 2.26
    lb=-500; ub=500; dim=50;
    fobj=@(x) 418.9829*numel(x) - sum(x.*sin(sqrt(abs(x))));

  case 'F27'   % Rastrigin
    lb=-5.12; ub=5.12; dim=50;
    fobj=@(x) sum(x.^2 - 10*cos(2*pi*x) + 10);

  case 'F28'   % Periodic  — global min = 0.9
    lb=-10; ub=10; dim=50;
    fobj=@(x) 1 + sum(sin(x).^2) - 0.1*exp(-sum(x.^2));

  case 'F29'   % Qing
    lb=-500; ub=500; dim=50;
    fobj=@(x) sum( (x(:).^2 - (1:numel(x))').^2 );

  case 'F30'   % Alpine N.1
    lb=-10; ub=10; dim=50;
    fobj=@(x) sum(abs(x.*sin(x) + 0.1*x));

  case 'F31'   % Xin-She Yang  (random eps per call — stochastic)
    lb=-5; ub=5; dim=50;
    fobj=@(x) sum(rand(size(x)) .* abs(x).^(1:numel(x)));

  case 'F32'   % Ackley
    lb=-32; ub=32; dim=50;
    fobj=@(x) -20*exp(-0.2*sqrt(sum(x.^2)/numel(x))) ...
              - exp(sum(cos(2*pi*x))/numel(x)) + 20 + exp(1);

  case 'F33'   % Trigonometric 2 — Fmin=1 (at xi=0.9 for all i)
    % Corrected: +1 offset, BOTH sin terms use xi (not x1)
    lb=-500; ub=500; dim=50;
    fobj=@(x) 1 + sum(8*sin(7*(x-0.9).^2).^2 + 6*sin(14*(x-0.9).^2).^2 + (x-0.9).^2);

  case 'F34'   % Salomon
    lb=-100; ub=100; dim=50;
    fobj=@(x) 1 - cos(2*pi*sqrt(sum(x.^2))) + 0.1*sqrt(sum(x.^2));

  case 'F35'   % Styblinski-Tang
    lb=-5; ub=5; dim=50;
    fobj=@(x) 0.5*sum(x.^4 - 16*x.^2 + 5*x);

  case 'F36'   % Griewank
    lb=-100; ub=100; dim=50;
    fobj=@(x) 1/4000*sum(x.^2) - prod(cos(x./sqrt(1:numel(x)))) + 1;

  case 'F37'   % Xin-She Yang N.4
    lb=-10; ub=10; dim=50;
    fobj=@(x) (sum(sin(x).^2) - exp(-sum(x.^2))) * exp(-sum(sin(sqrt(abs(x))).^2));

  case 'F38'   % Xin-She Yang N.2
    lb=-2*pi; ub=2*pi; dim=50;
    fobj=@(x) sum(abs(x)) * exp(-sum(sin(x.^2)));

  case 'F39'   % Generalized Penalized (same form as F12)
    lb=-50; ub=50; dim=50;
    fobj=@F12_func;

  case 'F40'   % Penalized (same form as F13)
    lb=-50; ub=50; dim=50;
    fobj=@F13_func;

  case 'F41'   % Eggcrate
    lb=-5; ub=5; dim=2;
    fobj=@(x) x(1)^2 + x(2)^2 + 25*(sin(x(1))^2 + sin(x(2))^2);

  case 'F42'   % Ackley N.3 — Fmin=-195.629
    % Corrected: second term is 5*(cos+sin) NOT 5*exp(cos+sin)
    lb=-32; ub=32; dim=2;
    fobj=@(x) -200*exp(-0.2*sqrt(x(1)^2+x(2)^2)) + 5*(cos(3*x(1)) + sin(3*x(2)));

  case 'F43'   % Adjiman
    lb=-1; ub=2; dim=2;
    fobj=@(x) cos(x(1))*sin(x(2)) - x(1)/(x(2)^2+1);

  case 'F44'   % Bird
    lb=-2*pi; ub=2*pi; dim=2;
    fobj=@(x) sin(x(1))*exp((1-cos(x(2)))^2) + cos(x(2))*exp((1-sin(x(1)))^2) + (x(1)-x(2))^2;

  case 'F45'   % Camel Six-Hump
    lb=-5; ub=5; dim=2;
    fobj=@(x) 4*x(1)^2 - 2.1*x(1)^4 + x(1)^6/3 + x(1)*x(2) - 4*x(2)^2 + 4*x(2)^4;

  case 'F46'   % Branin RCOS
    lb=-5; ub=10; dim=2;
    fobj=@(x) (x(2)-5.1/(4*pi^2)*x(1)^2+5/pi*x(1)-6)^2 + 10*(1-1/(8*pi))*cos(x(1)) + 10;

  case 'F47'   % Hartman 3  — global min = -3.862782
    lb=0; ub=1; dim=3;
    fobj=@F47_func;

  case 'F48'   % Hartman 6  — global min = -3.32237
    lb=0; ub=1; dim=6;
    fobj=@F48_func;

  case 'F49'   % Cross-in-tray
    lb=-10; ub=10; dim=2;
    fobj=@(x) -0.0001*(abs(sin(x(1))*sin(x(2)) ...
              *exp(abs(100-sqrt(x(1)^2+x(2)^2)/pi)))+1)^0.1;

  case 'F50'   % Bartels Conn  — global min = 1
    lb=-500; ub=500; dim=2;
    fobj=@(x) abs(x(1)^2+x(2)^2+x(1)*x(2)) + abs(sin(x(1))) + abs(cos(x(2)));

  otherwise
    error('Unknown benchmark function: %s', F);
end
end


%% ======================================================================
%%  HELPER SUBFUNCTIONS
%% ======================================================================

function val = F12_func(x)
    n   = numel(x);
    y   = 1 + (x(:)'+1)/4;           % force row
    val = (pi/n)*(10*sin(pi*y(1))^2 ...
          + sum((y(1:end-1)-1).^2.*(1+10*sin(pi*y(2:end)).^2)) ...
          + (y(end)-1)^2) ...
          + sum(u_pen(x(:)',10,100,4));
end

function val = F13_func(x)
    xr  = x(:)';                       % force row
    val = 0.1*(sin(3*pi*xr(1))^2 ...
          + sum((xr(1:end-1)-1).^2.*(1+sin(3*pi*xr(2:end)).^2)) ...
          + (xr(end)-1)^2*(1+sin(2*pi*xr(end))^2)) ...
          + sum(u_pen(xr,5,100,4));
end

function val = u_pen(x,a,k,m)
    val = k*((x>a).*(x-a).^m + (x<-a).*(-x-a).^m);
end

function val = F14_func(x)
    a = [-32,-16,0,16,32,-32,-16,0,16,32,-32,-16,0,16,32,-32,-16,0,16,32,-32,-16,0,16,32;
         -32,-32,-32,-32,-32,-16,-16,-16,-16,-16,0,0,0,0,0,16,16,16,16,16,32,32,32,32,32];
    col_sums = sum((x(:)-a).^2, 1);
    val = (1/500 + sum(1./((1:25)+col_sums)))^(-1);
end

function val = F15_func(x)
    ak = [.1957,.1947,.1735,.16,.0844,.0627,.0456,.0342,.0323,.0235,.0246];
    bk = 1./[.25,.5,1,2,4,6,8,10,12,14,16];
    val = sum((ak - x(1)*(bk.^2+bk*x(2))./(bk.^2+bk*x(3)+x(4))).^2);
end

function val = F19_func(x)
    alpha = [1; 1.2; 3; 3.2];
    A = [3,   10,  30;
         0.1, 10,  35;
         3,   10,  30;
         0.1, 10,  35];
    P = 1e-4*[3689,1170,2673;
              4699,4387,7470;
              1091,8732,5547;
               381,5743,8828];
    xr = reshape(x(1:3), 1, 3);       % 1x3 row — critical fix
    val = -sum(alpha .* exp(-sum(A.*(xr-P).^2, 2)));
end

function val = F20_func(x)
    alpha = [1; 1.2; 3; 3.2];
    A = [10,   3,   17,  3.5, 1.7,  8;
         0.05, 10,  17,  0.1, 8,   14;
         3,    3.5, 1.7, 10,  17,   8;
         17,   8,   0.05,10,  0.1, 14];
    P = 1e-4*[1312,1696,5569, 124,8283,5886;
              2329,4135,8307,3736,1004,9991;
              2348,1451,3522,2883,3047,6650;
              4047,8828,8732,5743,1091, 381];
    xr = reshape(x(1:6), 1, 6);       % 1x6 row — critical fix
    val = -sum(alpha .* exp(-sum(A.*(xr-P).^2, 2)));
end

function val = F_shekel(x, m)
    a = [4,4,4,4; 1,1,1,1; 8,8,8,8; 6,6,6,6; 3,7,3,7;
         2,9,2,9; 5,5,3,3; 8,1,8,1; 6,2,6,2; 7,3.6,7,3.6];
    c = [0.1;0.2;0.2;0.4;0.4;0.6;0.3;0.7;0.5;0.5];
    xr = reshape(x(1:4), 1, 4);       % 1x4 row — critical fix
    val = -sum(1 ./ (sum((xr-a(1:m,:)).^2, 2) + c(1:m)));
end

function val = F47_func(x)
    alpha = [1; 1.2; 3; 3.2];
    A = [3,   10,  30;
         0.1, 10,  35;
         3,   10,  30;
         0.1, 10,  35];
    P = 1e-4*[3689,1170,2673;
              4699,4387,7470;
              1091,8732,5547;
               381,5743,8828];
    xr = reshape(x(1:3), 1, 3);
    val = -sum(alpha .* exp(-sum(A.*(xr-P).^2, 2)));
end

function val = F48_func(x)
    alpha = [1; 1.2; 3; 3.2];
    A = [10,   3,   17,  3.5, 1.7,  8;
         0.05, 10,  17,  0.1, 8,   14;
         3,    3.5, 1.7, 10,  17,   8;
         17,   8,   0.05,10,  0.1, 14];
    P = 1e-4*[1312,1696,5569, 124,8283,5886;
              2329,4135,8307,3736,1004,9991;
              2348,1451,3522,2883,3047,6650;
              4047,8828,8732,5743,1091, 381];
    xr = reshape(x(1:6), 1, 6);
    val = -sum(alpha .* exp(-sum(A.*(xr-P).^2, 2)));
end
