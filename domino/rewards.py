"""Potenciais cooperativos calculados exclusivamente com contagens públicas."""


def team_hand_potential(counts, seat, lead_weight=.06, balance_weight=.02):
    """Prioriza o parceiro mais perto de bater e considera a dupla inteira.

    Valores positivos: vantagem de menos pedras para a dupla do observador.
    Os dois parceiros recebem o mesmo valor; a dupla adversária recebe o oposto.
    Não avalia quais pedras os outros jogadores têm ou quantas jogadas legais teriam.
    """
    own = (counts[seat], counts[(seat + 2) % 4])
    opponents = (counts[(seat + 1) % 4], counts[(seat + 3) % 4])
    lead = (min(opponents) - min(own)) / 6
    balance = (sum(opponents) - sum(own)) / 12
    return lead_weight * lead + balance_weight * balance
