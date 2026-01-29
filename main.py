import math
import torch
import gpytorch
# Montando um modelo de regressão usando processos gaussianos para prever uma função senoidal com ruído
# Que define: 1) Um modelo GP com kernel RBF 2) Ruído nos dados (via GaussianLikelihood) 3) Predições probabilísticas (com média e incerteza)
# y = f(x,theta) + e

train_x= torch.linspace(0,1,100) # 100 pontos gerados no intervalo [0,1]
# sin(2πx) + ruído ~ N(0, 1) + escala o ruído para N(0, 0.04)
train_y = torch.sin(train_x*(2*math.pi)) + torch.randn(train_x.size())*math.sqrt(0.04)

## Modelo
class ExtactModel(gpytorch.models.ExactGP):
    def __init__(self, train_x, train_y, likelihood):
        super(ExtactModel, self).__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, x):
        mean_x = self.mean_module(x)
        covar_x = self.covar_modele(x)

# inicialização likelihood e modelo

likelihood = gpytorch.likelihoods.GaussianLikelihood()
model = ExtactModel(train_x, train_y, likelihood)

for param_name, param in model.named_parameters():
    print(f'Nome dos parâmetros: {param_name:42} valor = {param.item()}')

likelihood = gpytorch.likelihoods.GaussianLikelihood(
    noise_constraint= gpytorch.constraints.GreaterThan(1e-3),
    noise_prior= gpytorch.priors.NormalPrior(0,1)
)

model = ExtactModel(train_x,train_y, likelihood)

model.state_dict()



