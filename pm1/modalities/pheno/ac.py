import torch
import numpy as np
import torch.nn as nn

parseFloat = lambda raw: float(raw[0] + '.'+raw[1:])
getconf = lambda tags, name: tags.split(name)[1].split('_')[0]

class AutoComplete(nn.Module):
    def __init__(self,
			indim=80, # input data dimension
			width=10, # encoding dim ratio; 10=x1.0, 20=x0.5
			latent_dim=None, # fixed latent dimension (overrides width if provided)
			n_depth=4, # number of layers between input layer & encoding layer
			n_multiples=0, # repeated layers of same dim per layer
			nonlin=lambda dim: torch.nn.LeakyReLU(inplace=True), # the nonlinearity. Negative slope is initialized by default at 0.01
			verbose=True
		):
        super().__init__()

        outdim = indim

        if verbose:
            print('WIDTH', width)
            print('DEPTH', n_depth)
            print('MULT', n_multiples)
            print('NONLIN', nonlin)
            print('In D', indim)
            print('OutD', outdim)
        spec = []
        
        # Calculate zdim based on either fixed latent_dim or width ratio
        if latent_dim is not None:
            zdim = latent_dim
        else:
            zdim = int(indim/width)
            
        zlist = list(np.linspace(indim, zdim, n_depth+1).astype(int))
        if verbose: print('Encoding progression:', zlist)

        for li in range(n_depth):
            dnow = zlist[li]
            dnext = zlist[li+1]
            spec += [(dnow, dnext)]
            if li != n_depth-1:
                for mm in range(n_multiples):
                    spec += [(dnext, dnext)]

        if verbose: print('Fc layers spec:', spec)

        encoder_layers = []
        for si, (d1, d2) in enumerate(spec):
            encoder_layers += [nn.Linear(d1, d2)]
            encoder_layers += [nonlin(d2)]

        self.encoder = nn.Sequential(*encoder_layers)
        
        decoder_layers = []
        for si, (d2, d1) in enumerate(spec[::-1]):
            d2 = outdim if si == len(spec)-1 else d2
            decoder_layers += [nn.Linear(d1, d2)]
            if si != len(spec)-1:
                decoder_layers += [nonlin(d2)]

        self.decoder = nn.Sequential(*decoder_layers)

        ###self.net = nn.Sequential(*layers)
        
        # initialize weights
        for layer in self.encoder:
            if isinstance(layer, nn.Linear):
                # Use leaky ReLU's negative slope for Kaiming init
                if isinstance(nonlin(1), nn.LeakyReLU):
                    if verbose: print('Using leaky ReLU initialization')
                    nn.init.kaiming_uniform_(layer.weight, a=0.01, nonlinearity='leaky_relu')
                else:
                    if verbose: print('Using ReLU initialization') 
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu')
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
        for layer in self.decoder:
            if isinstance(layer, nn.Linear):
                # Use leaky ReLU's negative slope for Kaiming init
                if isinstance(nonlin(1), nn.LeakyReLU):
                    if verbose: print('Using leaky ReLU initialization')
                    nn.init.kaiming_uniform_(layer.weight, a=0.01, nonlinearity='leaky_relu')
                else:
                    if verbose: print('Using ReLU initialization')
                    nn.init.kaiming_uniform_(layer.weight, nonlinearity='relu') 
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

        if verbose: print('Zdim:', zlist[-1])

    def forward(self, x):
        emb = self.encoder(x)
        x = self.decoder(emb)
        return x, emb
        
    def decode_embedding(self, emb):
        """
        Decode a latent embedding back to the original feature space.
        
        Args:
            emb (torch.Tensor): The latent embedding tensor to decode
            
        Returns:
            torch.Tensor: The decoded features in the original feature space
        """
        return self.decoder(emb)
