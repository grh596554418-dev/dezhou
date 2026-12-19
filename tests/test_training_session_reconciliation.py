from unittest import TestCase

from poker_ai_pro.state import recover_stack_wagers


class TrainingSessionReconciliationTest(TestCase):
    def test_missing_all_in_ribbon_requires_independent_total(self):
        previous = (0,0,0,84,0,0,6,6,3)
        stacks = (1323,3000,717,624,3029,903,3554,894,1785)
        after = (*stacks[:2],0,*stacks[3:])
        current = (*previous[:2],None,*previous[3:])
        labels = (None,None,None,"raise","fold","fold","call",None,None)
        self.assertEqual(recover_stack_wagers(843,27,previous,stacks,current,after,labels),
                         (0,0,717,84,0,0,6,6,3))
        self.assertIsNone(recover_stack_wagers(842,27,previous,stacks,current,after,labels))
        self.assertIsNone(recover_stack_wagers(843,27,previous,stacks,current,(1322,*after[1:]),labels))
