function liver_spurs_graph()
% The local MEDI installation supplies its licensed graph-cut routines.
root = getenv('QSM_MEDI_FUNCTIONS');
addpath(root,fullfile(root,'_spurs_gc'));
work = getenv('QSM_FIELD_WORK');
src = load(fullfile(work,'graph_input.mat'));
t = double(src.te_s(:)');
dt = t(2)-t(1);
assert(all(abs(diff(t)-dt)<5e-6), 'SPURS assumes nearly uniform echo spacing');
m = logical(src.mask);
S = double(src.mag).*exp(1i*double(src.phase));
clearvars -except root work t dt m S src
mag1 = abs(S(:,:,:,1));
scale = median(mag1(m));
assert(scale>0);
S = S / scale;
weight = sqrt(sum(abs(S).^2,4)); 
weight(~m) = 0;
% Fit_ppm_complex_TE conjugates internally; net sign is native exp(+i*phase).
raw = Fit_ppm_complex_TE(conj(S), t);
raw(~isfinite(raw) | ~m) = 0;
[unw, unwrap_iters] = phase_unwrap_3d(double(raw),2,weight,double(src.voxel_mm(:)'), 'verbose','no');
fat_hz = -3.5e-6*double(src.center_hz);
eff = mod(fat_hz+.5/dt,1/dt)-.5/dt;
w = abs(eff*2*dt);
if eff>0
    [~,~,uf,unfat_iters] = unwrap_unfat_3dP(double(src.voxel_mm(:)'),weight,w,unw,2);
else
    [~,~,uf,unfat_iters] = unwrap_unfat_3dN(double(src.voxel_mm(:)'),weight,w,unw,2);
end
initial_hz = single(uf/(2*pi*dt));
assert(all(isfinite(initial_hz(m))));
initial_hz(~m) = 0;
save(fullfile(work,'graph_result.mat'),'initial_hz','eff','unwrap_iters','unfat_iters','-v7');
end
