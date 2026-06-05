%_________________________________________________________________________%
%  Morabaraba Optimization Algorithm (MOA)                                %
%  Source code demo version 1.0                                           %
%                                                                          %
%  initialization.m - generates a uniform random initial population        %
%  (players' starting positions before any cows are placed).               %
%                                                                          %
%  Author and programmer: Bonginkosi A. Thango                            %
%                         University of Johannesburg, South Africa        %
%  e-Mail: bonginkosit@uj.ac.za                                           %
%                                                                          %
%  Please refer to the main paper:                                        %
%  Bonginkosi A. Thango,                                                  %
%  Morabaraba Optimization Algorithm: A novel socio-game-inspired         %
%  meta-heuristic for global optimization, Mathematics, MDPI, 2026.       %
%_________________________________________________________________________%

function Positions = initialization(SearchAgents_no, dim, ub, lb)

Boundary_no = size(ub, 2);  % Number of boundaries

if Boundary_no == 1
    % If all variables share the same upper and lower bounds
    Positions = rand(SearchAgents_no, dim) .* (ub - lb) + lb;
else
    % If each variable has its own unique bounds
    Positions = zeros(SearchAgents_no, dim);
    for i = 1:dim
        ub_i = ub(i);
        lb_i = lb(i);
        Positions(:, i) = rand(SearchAgents_no, 1) .* (ub_i - lb_i) + lb_i;
    end
end

end
