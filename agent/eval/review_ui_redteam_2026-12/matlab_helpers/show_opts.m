function show_opts(sd, root)
addpath(genpath(fullfile(root, 'ca_source_extraction')));
d = load(fullfile(sd, 'review_neuron.mat'));
n = d.neuron;
disp(n.options.deconv_options);
fprintf('deconv_flag %d, maxIter %d, min_pixel %d, gSiz %g, gSig %g, search_method %s, Fs %g\n', n.options.deconv_flag, n.options.maxIter, n.options.min_pixel, n.options.gSiz, n.options.gSig, n.options.search_method, n.Fs);
fprintf('kernel_pars size %s, A %s, C %s, S %s, C_raw %s\n', mat2str(size(n.P.kernel_pars)), mat2str(size(n.A)), mat2str(size(n.C)), mat2str(size(n.S)), mat2str(size(n.C_raw)));
disp(fieldnames(n.P)');
end
